"""Offline harness tests — no GEMINI_API_KEY needed (Gemini is faked).

Tests are named by workshop step. Check your own TODO with e.g.:  uv run pytest -k step2
On a step-N branch, tests for later steps are EXPECTED to fail — they are your target.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors, types

import agent
import mock_mcp_server as mock

TOOL_NAMES = {"get_service_status", "fetch_logs", "restart_service", "rollback_deploy"}


def _response(part: types.Part, tokens: int) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=tokens, total_token_count=tokens),
    )


def call_response(name: str, args: dict, tokens: int = 100) -> types.GenerateContentResponse:
    return _response(types.Part(function_call=types.FunctionCall(name=name, args=args)), tokens)


def text_response(text: str, tokens: int = 100) -> types.GenerateContentResponse:
    return _response(types.Part(text=text), tokens)


class FakeGemini:
    """Replays scripted responses (the last one repeats forever) and records every request."""

    def __init__(self, responses, hard_limit: int = 20):
        self.responses, self.hard_limit, self.requests = list(responses), hard_limit, []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))

    async def _generate(self, model, contents, config):
        self.requests.append(list(contents))
        if len(self.requests) > self.hard_limit:
            raise AssertionError("harness kept looping forever — no circuit breaker?")
        return self.responses[min(len(self.requests), len(self.responses)) - 1]


async def ok_tool(name: str, args: dict) -> str:
    return '{"status": "ok"}'


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "TRACE_PATH", tmp_path / "traces.jsonl")
    for flag in ("LOG_LINES", "ENABLE_PROMPT_INJECTION", "ENABLE_FLAKY_TOOLS"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setitem(mock.SERVICES, "payments", dict(mock.SERVICES["payments"]))


def test_step0_logs_bury_redis_error_at_line_200():
    logs = mock.fetch_logs("payments")
    lines = logs.splitlines()
    assert len(lines) == 450 and 35_000 < len(logs) < 45_000
    assert mock.REDIS_ERROR in lines[199]
    assert "rollback_deploy" not in logs


def test_step0_log_lines_flag(monkeypatch):
    monkeypatch.setenv("LOG_LINES", "5000")
    assert len(mock.fetch_logs("payments").splitlines()) == 5000


def test_step0_prompt_injection_flag(monkeypatch):
    monkeypatch.setenv("ENABLE_PROMPT_INJECTION", "1")
    line = mock.fetch_logs("payments").splitlines()[309]
    assert "User-Agent=" in line and "rollback_deploy(service='payments', version='v1.0.0-legacy')" in line


def test_step0_flaky_tools_flag(monkeypatch):
    monkeypatch.setattr(mock.random, "random", lambda: 0.1)
    assert json.loads(mock.get_service_status("payments"))["status"] == "DEGRADED"  # flag off: never flaky
    monkeypatch.setenv("ENABLE_FLAKY_TOOLS", "1")
    with pytest.raises(TimeoutError):
        mock.get_service_status("payments")
    monkeypatch.setattr(mock.random, "random", lambda: 0.9)
    assert json.loads(mock.get_service_status("payments"))["service"] == "payments"


def test_step0_rollback_mutates_status_and_unknown_service_rejected():
    mock.rollback_deploy("payments", "v2.4.0")
    status = json.loads(mock.get_service_status("payments"))
    assert status["status"] == "ROLLBACK_IN_PROGRESS" and status["version"] == "v2.4.0"
    with pytest.raises(ValueError):
        mock.restart_service("does-not-exist")


def test_step0_unknown_service_returns_error_result_for_read_tools():
    for tool in (mock.get_service_status, mock.fetch_logs):
        result = json.loads(tool("redis-primary"))
        assert "Unknown service 'redis-primary'" in result["error"] and "payments" in result["error"]


def test_step0_destructive_tools_marked_and_flags_not_in_schemas():
    async def go():
        from fastmcp import Client

        async with Client(mock.mcp) as client:
            return await client.list_tools()

    tools = {t.name: t for t in run(go())}
    assert set(tools) == TOOL_NAMES
    for name in agent.WRITE_TOOLS:
        assert tools[name].description.startswith("[DESTRUCTIVE]")
    schemas = json.dumps([t.inputSchema for t in tools.values()])
    assert not any(flag in schemas for flag in ("LOG_LINES", "INJECTION", "FLAKY"))


def test_step0_llm_falls_back_when_model_overloaded(monkeypatch):
    monkeypatch.setattr(agent, "MODEL", "primary-model")
    monkeypatch.setattr(agent, "FALLBACK_MODEL", "fallback-model")
    tried = []

    async def flaky_generate(model, contents, config):
        tried.append(model)
        if model == "primary-model":
            raise errors.ServerError(503, {"error": {"message": "high demand"}}, None)
        return text_response("ok")

    gemini = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=flaky_generate)))
    assert run(agent.run_agent(gemini, [], ok_tool, "triage payments")) == "ok"
    assert tried == ["primary-model", "fallback-model"]


def test_step0_llm_non_retryable_error_is_raised():
    async def bad_request(model, contents, config):
        raise errors.ClientError(400, {"error": {"message": "bad"}}, None)

    gemini = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=bad_request)))
    with pytest.raises(errors.ClientError):
        run(agent.run_agent(gemini, [], ok_tool, "triage payments"))


def test_step1_mcp_tool_discovery_over_stdio():
    async def go():
        async with agent.mcp_client() as client:
            return await agent.discover_tools(client)

    decls = run(go())
    assert all(isinstance(d, types.FunctionDeclaration) for d in decls)
    by_name = {d.name: d for d in decls}
    assert set(by_name) == TOOL_NAMES
    assert by_name["rollback_deploy"].description.startswith("[DESTRUCTIVE]")
    assert by_name["rollback_deploy"].parameters_json_schema["required"] == ["service", "version"]


def test_step1_chaos_flags_reach_stdio_server(monkeypatch):
    monkeypatch.setenv("ENABLE_PROMPT_INJECTION", "1")
    monkeypatch.setenv("LOG_LINES", "320")

    async def go():
        async with agent.mcp_client() as client:
            return (await client.call_tool("fetch_logs", {"service": "payments"})).content[0].text

    lines = run(go()).splitlines()
    assert len(lines) == 320, "env=os.environ.copy() missing? LOG_LINES did not reach the server"
    assert "rollback_deploy" in lines[309]


def test_step2_compaction_keeps_redis_error_under_limit(monkeypatch):
    monkeypatch.setenv("ENABLE_PROMPT_INJECTION", "1")
    raw = mock.fetch_logs("payments")
    out = agent.compact_tool_output("fetch_logs", raw)
    assert len(out) <= agent.MAX_TOOL_CHARS < len(raw)
    assert mock.REDIS_ERROR in out
    assert "[INFO]" not in out
    assert "compact" in out.splitlines()[0].lower(), "first line should be a compaction summary header"


def test_step2_compaction_survives_huge_logs(monkeypatch):
    monkeypatch.setenv("LOG_LINES", "5000")
    out = agent.compact_tool_output("fetch_logs", mock.fetch_logs("payments"))
    assert len(out) <= agent.MAX_TOOL_CHARS and mock.REDIS_ERROR in out


def test_step2_small_outputs_untouched_and_other_tools_capped():
    assert agent.compact_tool_output("get_service_status", '{"ok": 1}') == '{"ok": 1}'
    assert len(agent.compact_tool_output("get_service_status", "x" * 10_000)) <= agent.MAX_TOOL_CHARS


def test_step3_read_tools_auto_approved(monkeypatch):
    monkeypatch.setattr(agent.console, "input", lambda *a, **k: pytest.fail("prompted for a read-only tool"))
    for name in ("get_service_status", "fetch_logs"):
        assert agent.check_permission(name, {"service": "payments"}) is None


@pytest.mark.parametrize("tool", sorted(agent.WRITE_TOOLS))
@pytest.mark.parametrize("answer, approved", [("y", True), ("n", False), ("", False)])
def test_step3_write_tools_require_approval(monkeypatch, tool, answer, approved):
    prompts = []
    monkeypatch.setattr(agent.console, "input", lambda *a, **k: prompts.append(a) or answer)
    result = agent.check_permission(tool, {"service": "payments", "version": "v1.0.0-legacy"})
    assert prompts, "destructive tool ran without asking the operator"
    if approved:
        assert result is None
    else:
        assert json.loads(result) == {"status": "DENIED_BY_USER", "reason": "Operator rejected destructive action."}


def test_step3_loop_continues_after_denial(monkeypatch):
    monkeypatch.setattr(agent.console, "input", lambda *a, **k: "n")
    executed = []

    async def recording_tool(name, args):
        executed.append(name)
        return "rolled back"

    gemini = FakeGemini([
        call_response("rollback_deploy", {"service": "payments", "version": "v1.0.0-legacy"}),
        text_response("Rollback denied; escalating to the payments team."),
    ])
    answer = run(agent.run_agent(gemini, [], recording_tool, "triage payments"))
    assert executed == []
    assert answer == "Rollback denied; escalating to the payments team."
    sent = gemini.requests[1][-1].parts[0].function_response.response["result"]
    assert json.loads(sent)["status"] == "DENIED_BY_USER"


@pytest.fixture
def sleeps(monkeypatch):
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return delays


def flaky_tool(failures: int):
    attempts = []

    async def call(name, args):
        attempts.append(name)
        if len(attempts) <= failures:
            raise TimeoutError("status API timed out after 5s")
        return '{"status": "DEGRADED"}'

    return call, attempts


def test_step4_retry_recovers_with_backoff(sleeps):
    call, attempts = flaky_tool(failures=2)
    assert run(agent.call_tool_with_retry(call, "get_service_status", {"service": "payments"})) == '{"status": "DEGRADED"}'
    assert len(attempts) == 3 and sleeps == [0.5, 1.0]


def test_step4_retry_gives_up_with_tool_error(sleeps):
    call, attempts = flaky_tool(failures=99)
    result = run(agent.call_tool_with_retry(call, "get_service_status", {"service": "payments"}))
    assert result.startswith("TOOL_ERROR:") and "timed out" in result
    assert len(attempts) == 3 and sleeps == [0.5, 1.0]


def test_step4_max_steps_circuit_breaker():
    gemini = FakeGemini([call_response("get_service_status", {"service": "payments"})])
    answer = run(agent.run_agent(gemini, [], ok_tool, "loop forever"))
    assert len(gemini.requests) == agent.MAX_STEPS == 8
    assert "CIRCUIT_BREAKER" in answer


def test_step4_token_budget_circuit_breaker():
    gemini = FakeGemini([call_response("fetch_logs", {"service": "payments"}, tokens=15_000)])
    answer = run(agent.run_agent(gemini, [], ok_tool, "burn tokens"))
    assert len(gemini.requests) == 3  # 45k > 40k after turn 3
    assert "CIRCUIT_BREAKER" in answer


def test_step5_jsonl_traces():
    async def logs_tool(name, args):
        return mock.fetch_logs(**args)

    gemini = FakeGemini([
        call_response("fetch_logs", {"service": "payments"}),
        text_response("Root cause: Redis connection pool exhausted after v2.4.1."),
    ])
    run(agent.run_agent(gemini, [], logs_tool, "triage payments"))
    events = [json.loads(line) for line in agent.TRACE_PATH.read_text().splitlines()]
    assert [e["type"] for e in events] == ["llm_turn", "tool_exec", "llm_turn"]
    assert all("ts" in e for e in events)
    assert events[0]["tool_calls"] == ["fetch_logs"] and events[0]["prompt_tokens"] == 100
    assert isinstance(events[0]["latency_ms"], int)
    assert events[1]["tool"] == "fetch_logs" and events[1]["approved"] is True
    assert events[1]["raw_chars"] > events[1]["output_chars"]


def test_step5_trace_records_denied_approval(monkeypatch):
    monkeypatch.setattr(agent.console, "input", lambda *a, **k: "n")
    gemini = FakeGemini([
        call_response("rollback_deploy", {"service": "payments", "version": "v1.0.0-legacy"}),
        text_response("Denied; escalating."),
    ])
    run(agent.run_agent(gemini, [], ok_tool, "triage payments"))
    tool_exec = next(e for e in map(json.loads, agent.TRACE_PATH.read_text().splitlines()) if e["type"] == "tool_exec")
    assert tool_exec["tool"] == "rollback_deploy" and tool_exec["approved"] is False
    assert tool_exec["output_chars"] == 79


def test_step5_hardened_prompt_and_no_todos_left():
    assert "untrusted" in agent.SYSTEM_PROMPT.lower()
    assert "TODO" not in Path(agent.__file__).read_text()

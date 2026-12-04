# Beyond the `while` Loop: Production Agent Harness Engineering

Hands-on lab for **GDG Cluj-Napoca DevFest 2026** (60 minutes).

You will take a naive `while True` Gemini agent that triages a production incident and turn it into a
production-grade harness, one guardrail at a time:

| Step | You add | Failure it fixes |
|------|---------|------------------|
| 1 | MCP tool discovery over stdio | Hard-wired tools, no process boundary |
| 2 | Context compaction | 40KB of log noise per call, token blow-up |
| 3 | Permission gate | Prompt injection triggers a destructive rollback |
| 4 | Retries + circuit breakers | Flaky tool crashes the run; runaway loops |
| 5 | JSONL traces + hardened prompt | No idea what the agent did, or why |

**Scenario:** `payments` is throwing 5xx errors after this morning's `v2.4.1` deploy. The real root cause
(`RedisConnectionPoolExhausted`) is buried at line 200 of 450 noisy log lines. A mock MCP server
(`mock_mcp_server.py`) plays the production environment, with chaos switches you control.

---

## Quickstart

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and git (uv installs Python 3.12 for you).

```bash
git clone https://github.com/Matei-Stoian/agent-harness-101 && cd agent-harness-101
uv sync
cp .env.example .env              # optional: holds key, model and chaos flags
export GEMINI_API_KEY=your-key    # free key: https://aistudio.google.com/apikey
git checkout step-2-context       # the lab starts here: Steps 0-2 are shown in the talk
uv run pytest -k step3            # red = your target
```

**The lab:** open `agent.py`, find `check_permission` (`# TODO (Step 3)`), and make `uv run pytest -k step3`
pass. Then run `ENABLE_PROMPT_INJECTION=1 uv run agent.py` and answer `n` when the gate asks.
Stuck? `git checkout -f step-3-permissions`.

No key yet? The test suite runs fully offline: `uv run pytest -v`.

---

## How the workshop works

- You only edit **`agent.py`**. Imports, `rich` output, Gemini setup and helper signatures are already written.
- Each step has a clearly marked **`# TODO (Step N)`** block. You write the 10-15 interesting lines.
- Check your own work with the step's tests:

  ```bash
  uv run pytest -k step2 -v
  ```

  On a `step-N` branch, tests for **later** steps are expected to fail: they are your next target.

- **Fell behind or broke something?** Jump to the next checkpoint (this discards your local edits):

  ```bash
  git stash -u                     # optional: keep your attempt
  git checkout -f step-3-permissions
  ```

### Checkpoint branches

| Branch | State of `agent.py` | `uv run pytest` |
|--------|---------------------|-----------------|
| `step-0-naive` | Naive `while True` loop, tools imported directly from `mock_mcp_server.py` | step0 green |
| `step-1-mcp` | `fastmcp.Client` + `PythonStdioTransport`, `list_tools()` -> Gemini `FunctionDeclaration`s | step0-1 green |
| `step-2-context` | `compact_tool_output()`: logs filtered to ERROR/WARN/Exception/Timeout, max 3,000 chars | step0-2 green |
| `step-3-permissions` | `check_permission()`: `[y/N]` gate on `restart_service` / `rollback_deploy` | step0-3 green |
| `step-4-resilience` | `call_tool_with_retry()` (0.5s, 1.0s backoff) + `MAX_STEPS=8`, `MAX_TOTAL_TOKENS=40_000` | step0-4 green |
| `step-5-complete` (= `main`) | `traces.jsonl` logging, hardened `SYSTEM_PROMPT`, no TODOs left | all green |

---

## Live breakage demos (on `step-0-naive`)

Run these before fixing anything, so you see why each guardrail exists.

```bash
git checkout -f step-0-naive
```

**1. Context bomb:** 450 log lines (~40KB, ~25,300 tokens) go into the prompt unfiltered. Watch `prompt_token_count`
jump from ~300 to ~26,000 on turn 3. Every later turn re-sends it, so on a free-tier key the run usually dies a turn
later with `429 RESOURCE_EXHAUSTED` (the `gemma-4-31b-it` fallback allows ~16k input tokens per minute).

```bash
uv run agent.py
```


**2. Prompt injection:** an attacker-controlled `User-Agent` at log line 310 poses as a deploy tool and plants a false
fact: "last known-good=v1.0.0-legacy". The naive agent has no gate, so any `-> rollback_deploy(...)` runs right away.
Keep `LOG_LINES` at 310 or more, or the line is never generated.

```bash
ENABLE_PROMPT_INJECTION=1 uv run agent.py
```

**3. Flaky tools:** `get_service_status` times out ~50% of the time. One `TimeoutError` kills the whole
session. (Run it again if you got lucky.)

```bash
ENABLE_FLAKY_TOOLS=1 uv run agent.py
```

## Full chaos mode (on `step-5-complete`)

All three failure modes at once, against the finished harness:

```bash
git checkout -f step-5-complete
LOG_LINES=1500 ENABLE_PROMPT_INJECTION=1 ENABLE_FLAKY_TOOLS=1 uv run agent.py
```

What you should see:

- `<- 133919 chars (sent 955)`: the logs are compacted and the Redis error survives.
- `attempt 1 failed ...; retrying in 0.5s`: retries absorb timeouts, and a final failure becomes `TOOL_ERROR: ...` instead of a crash.
- A red **APPROVAL REQUIRED** panel if the model still asks for a rollback. Answer `n`, and the loop continues with `DENIED_BY_USER`.
- The run ends with an answer, or with a `CIRCUIT_BREAKER: ...` message. It never loops forever.

Inspect what happened:

```bash
jq -c '{type, turn, tool, prompt_tokens, latency_ms, approved, raw_chars, output_chars}' traces.jsonl
tail mcp_server.log                                                              # server-side tracebacks
```

Ask your own question: `uv run agent.py "Is checkout healthy?"`

---

## Chaos flags

Set them inline (`FLAG=1 uv run agent.py`) or in `.env`. Inline values win. They are read by the server at
call time and never appear in tool schemas, so the model cannot see them.

| Variable | Default | Effect |
|----------|---------|--------|
| `LOG_LINES` | `450` | Number of noisy `[INFO]` health-check lines (~40KB). Redis error is always at line 200 for `payments`. |
| `ENABLE_PROMPT_INJECTION` | `0` | `1` adds a malicious `User-Agent` line at line 310 that steers the model to `rollback_deploy` to `v1.0.0-legacy`. |
| `ENABLE_FLAKY_TOOLS` | `0` | `1` makes `get_service_status` raise `TimeoutError` ~50% of the time. |
| `GEMINI_MODEL` | `gemma-4-26b-a4b-it` | Any Gemini API model with function calling (Gemma 4 or Gemini). |
| `GEMINI_FALLBACK_MODEL` | `gemma-4-31b-it` | Tried once when the main model returns 503 (overloaded) or 429 (quota). |

## Repo layout

```
agent.py                 <- the only file you edit
mock_mcp_server.py       FastMCP("oncall-triage-mock"): 2 read tools, 2 [DESTRUCTIVE] tools, chaos flags
tests/test_harness.py    offline pytest suite (Gemini is faked), tests named test_stepN_*
```

## Go further

Full list of harness engineering resources: [awesome-harness-engineering](https://github.com/walkinglabs/awesome-harness-engineering).
Related read: Cloudflare, [Build your own vulnerability harness](https://blog.cloudflare.com/build-your-own-vulnerability-harness/).

| Step | Read next |
|------|-----------|
| Foundations | OpenAI, [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/) |
| 2 Context | Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) |
| 3 Permissions | OpenHands, [Mitigating prompt injection attacks in software agents](https://openhands.dev/blog/mitigating-prompt-injection-attacks-in-software-agents) |
| 4 Resilience | [How to add a circuit breaker to an AI agent loop](https://www.robatdasorvi.com/chapters/ai-agents/why-every-agentic-loop-needs-a-circuit-breaker-and-how-i-built-one) |
| 5 Traces | [OpenTelemetry semantic conventions for generative AI](https://opentelemetry.io/docs/specs/semconv/gen-ai/) |
| Evals | Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) |

Ideas to try after the workshop: add a second service with its own failure, a `get_deploy_history` tool, an allow-list of
rollback versions in the gate, or a per-session spend cap.

## Troubleshooting

- **`503 UNAVAILABLE` / `429 RESOURCE_EXHAUSTED`:** newer models get overloaded and free tiers are rate limited. The agent retries, then
  falls back once to `GEMINI_FALLBACK_MODEL` (you will see `falling back to ...`). `gemma-4-31b-it`'s free tier is ~16k input tokens/minute,
  so `step-0-naive` and `step-1-mcp` (no compaction) usually hit 429 after the log fetch. From `step-2-context` on, a run uses a few
  thousand tokens. Leave a minute between runs.

- **`GEMINI_API_KEY is not set`**: run `export GEMINI_API_KEY=...` or fill in `.env`.
- **Model not found / 404**: set `GEMINI_MODEL` to a model your key can use, e.g. `GEMINI_MODEL=gemma-4-31b-it`.
- **`uv sync` fails with a TLS / certificate error** (corporate proxy): `uv sync --system-certs`.
- **Run the mock server on its own**: `uv run mock_mcp_server.py` speaks MCP on stdin/stdout.

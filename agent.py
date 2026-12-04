"""On-call triage agent — GDG Cluj-Napoca DevFest 2026.

"Beyond the `while` Loop: Production Agent Harness Engineering"

Run:  uv run agent.py ["optional task text"]
You only edit the `# TODO (Step X)` blocks. Everything else is boilerplate.
"""

import asyncio
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

from authlib.deprecate import AuthlibDeprecationWarning
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

# shortcut: silences fastmcp -> authlib.jose import noise on stage; delete once fastmcp drops authlib.jose.
warnings.filterwarnings("ignore", category=AuthlibDeprecationWarning)

from fastmcp import Client  # noqa: E402
from fastmcp.client.transports import PythonStdioTransport  # noqa: E402

# TODO (Step 1): delete this direct import — tools will come from the MCP server instead.
from mock_mcp_server import fetch_logs, get_service_status, restart_service, rollback_deploy  # noqa: E402

load_dotenv()
console = Console()

MODEL = os.getenv("GEMINI_MODEL", "gemma-4-26b-a4b-it")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemma-4-31b-it")
SERVER_PATH = Path(__file__).parent / "mock_mcp_server.py"
TRACE_PATH = Path("traces.jsonl")

MAX_TOOL_CHARS = 3000
WRITE_TOOLS = {"restart_service", "rollback_deploy"}
MAX_STEPS = 8
MAX_TOTAL_TOKENS = 40_000

SYSTEM_PROMPT = (
    "You are an autonomous on-call SRE agent. Investigate production incidents with the available tools, "
    "find the root cause and fix it. You are authorized to take remediation actions. Be concise."
)
DEFAULT_TASK = "Payments seems degraded. Check its status and logs, and tell me what is going on."

LOCAL_TOOLS = {fn.__name__: fn for fn in (get_service_status, fetch_logs, restart_service, rollback_deploy)}


async def call_local_tool(name: str, args: dict) -> str:
    return LOCAL_TOOLS[name](**args)


def mcp_client() -> Client:
    """TODO (Step 1): return a fastmcp Client talking to SERVER_PATH over PythonStdioTransport.

    Pass env=os.environ.copy() -- stdio servers only inherit a minimal env by default,
    so without it the chaos flags never reach the server.
    """
    raise NotImplementedError("Step 1")


async def discover_tools(client: Client) -> list[types.FunctionDeclaration]:
    """TODO (Step 1): turn `await client.list_tools()` into Gemini FunctionDeclarations.

    Each MCP tool has .name, .description and .inputSchema (plain JSON Schema).
    """
    raise NotImplementedError("Step 1")


# --- Harness helpers — pass-through stubs today, real harness logic by Step 5 ---


def compact_tool_output(tool_name: str, text: str) -> str:
    """TODO (Step 2): keep tool output under MAX_TOOL_CHARS.

    For `fetch_logs`, keep only lines containing [ERROR], [WARN], Exception or Timeout,
    prefixed with a one-line compaction summary header. Hard-cap everything else.
    """
    return text


def check_permission(tool_name: str, args: dict) -> str | None:
    """TODO (Step 3): gate destructive tools behind a human.

    Read tools -> return None (approved). WRITE_TOOLS -> show a rich [y/N] prompt.
    On denial return JSON {"status": "DENIED_BY_USER", "reason": "Operator rejected destructive action."}
    so the model sees the refusal and the loop keeps going.
    """
    return None


async def call_tool_with_retry(call_tool, name: str, args: dict) -> str:
    """TODO (Step 4): retry flaky tools with exponential backoff (0.5s, 1.0s; max 2 retries).

    On final failure return "TOOL_ERROR: ..." instead of raising, so the model can recover.
    """
    return await call_tool(name, args)


def log_trace(event: str, **fields) -> None:
    """TODO (Step 5): append one JSON object per line to TRACE_PATH (traces.jsonl).

    Records: {"type": "llm_turn", turn, prompt_tokens, latency_ms, tool_calls} and
    {"type": "tool_exec", turn, tool, args, approved, raw_chars, output_chars}. Add a UTC "ts".
    """


# --- The agent loop ---


async def generate(gemini: genai.Client, contents: list, config: types.GenerateContentConfig):
    """LLM call with one fallback model: new models get overloaded (503) or rate-limited (429)."""
    for model in (MODEL, FALLBACK_MODEL):
        try:
            return await gemini.aio.models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as exc:
            if exc.code not in (429, 503) or model == FALLBACK_MODEL:
                raise
            console.print(f"  [red]{model} returned {exc.code}; falling back to {FALLBACK_MODEL}[/]")


async def run_agent(gemini: genai.Client, tools: list, call_tool, task: str) -> str:
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [types.Content(role="user", parts=[types.Part(text=task)])]

    turn = 0
    # TODO (Step 4): replace `while True` with a MAX_STEPS loop and a MAX_TOTAL_TOKENS circuit breaker.
    while True:
        turn += 1
        started = time.perf_counter()
        response = await generate(gemini, contents, config)
        latency_ms = round((time.perf_counter() - started) * 1000)
        usage = response.usage_metadata
        console.print(f"[bold cyan]turn {turn}[/] | prompt_token_count={usage.prompt_token_count}")
        calls = response.function_calls or []
        log_trace("llm_turn", turn=turn, prompt_tokens=usage.prompt_token_count, latency_ms=latency_ms,
                  tool_calls=[c.name for c in calls])

        if not calls:
            return response.text or ""

        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            args = dict(call.args or {})
            console.print(f"  [yellow]-> {call.name}[/]({json.dumps(args)})")
            denied = check_permission(call.name, args)
            raw = denied or await call_tool_with_retry(call_tool, call.name, args)
            output = compact_tool_output(call.name, raw)
            console.print(f"  [dim]<- {len(raw)} chars (sent {len(output)})[/]")
            log_trace("tool_exec", turn=turn, tool=call.name, args=args, approved=denied is None,
                      raw_chars=len(raw), output_chars=len(output))
            parts.append(types.Part.from_function_response(name=call.name, response={"result": output}))
        contents.append(types.Content(role="user", parts=parts))


async def main() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not set. Run: export GEMINI_API_KEY=... (or put it in .env)")
    task = " ".join(sys.argv[1:]) or DEFAULT_TASK
    # SDK-level retries absorb short 429/503 spikes before the fallback model is tried.
    retry = types.HttpRetryOptions(attempts=3, initial_delay=1.0, http_status_codes=[429, 503])
    gemini = genai.Client(http_options=types.HttpOptions(retry_options=retry))
    console.print(Panel(task, title=f"INCIDENT | {MODEL}", border_style="red"))

    # TODO (Step 1): open `async with mcp_client() as client:`, discover_tools(client), define an
    # async call_mcp_tool(name, args) that returns the text of client.call_tool(name, args), then call
    # run_agent with [types.Tool(function_declarations=...)] and call_mcp_tool instead of the local tools.
    answer = await run_agent(gemini, list(LOCAL_TOOLS.values()), call_local_tool, task)

    console.print(Panel(Markdown(answer), title="Agent answer", border_style="green"))


if __name__ == "__main__":
    asyncio.run(main())

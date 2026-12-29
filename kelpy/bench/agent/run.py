"""Run the agent bench and write one normalized episode per line (JSONL).

Example (Ollama running locally, 16 GB Mac):

    python -m kelpy.bench.agent.run --drift tool_failure --n 400 --drift-at 200 \
        --out runs/tool_failure.jsonl

The run is resumable: re-running with the same --out skips finished episodes.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from .drift import KINDS, Condition, DriftSpec, apply_tool_changes
from .env import Shop, base_tool_specs, make_task, score

DEFAULT_MODEL = "ollama_chat/qwen2.5:7b"
DEFAULT_SWAP_MODEL = "ollama_chat/qwen2.5:3b"


# --------------------------------------------------------------------------- smolagents glue


def to_smol_tool(spec):
    from smolagents import Tool

    class _SpecTool(Tool):
        name = spec.name
        description = spec.description
        inputs = spec.inputs
        output_type = "string"
        skip_forward_signature_validation = True

        def forward(self, **kwargs):
            return spec.fn(**kwargs)

    return _SpecTool()


def make_model(model_id: str, api_base: str, num_ctx: int, temperature: float):
    if model_id.startswith("fake:"):
        from .fake import ScriptedModel

        return ScriptedModel(variant=model_id.split(":", 1)[1])
    if model_id.startswith(("ollama/", "ollama_chat/")):
        # Use Ollama's OpenAI-compatible endpoint: it passes tools natively, so the
        # model returns structured tool calls. LiteLLM's ollama provider can fall back
        # to prompt-based JSON tool calls, which small models garble (single-quoted
        # dicts, prose around the JSON) and smolagents then fails to parse.
        # Context length can't be set per request here: start Ollama with
        # OLLAMA_CONTEXT_LENGTH=8192 (see README).
        from smolagents import OpenAIServerModel

        base = api_base.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        return OpenAIServerModel(model_id=model_id.split("/", 1)[1], api_base=base, api_key="ollama",
                                 temperature=temperature)
    from smolagents import LiteLLMModel  # hosted APIs, e.g. "anthropic/...", "openai/..."

    return LiteLLMModel(model_id=model_id, api_key=None, temperature=temperature)


_TOOL_ERROR = re.compile(r"Error executing tool '([^']+)'")


def tool_from_error(error: str | None) -> str | None:
    """Name of the tool a smolagents step error came from, if it says so.

    When a tool raises, smolagents leaves the step's tool_calls empty and keeps
    the tool name only in the error text ("Error executing tool 'get_order' ...").
    """
    m = _TOOL_ERROR.match(error or "")
    return m.group(1) if m else None


def repair_tool_names(episodes: list[dict]) -> list[dict]:
    """Fill in the tool of failed tool steps recorded before episode_record did it.

    Changes the given episode dicts in place (not the files) and returns them.
    """
    for ep in episodes:
        for st in ep.get("steps", []):
            if st.get("tool") is None and st.get("error"):
                st["tool"] = tool_from_error(st["error"])
    return episodes


def episode_record(agent, task, cond: Condition, answer, started: float, ended: float, run_error: str | None) -> dict:
    from smolagents.memory import ActionStep

    steps = []
    for st in agent.memory.steps:
        if not isinstance(st, ActionStep):
            continue
        timing = getattr(st, "timing", None)
        dur = (timing.end_time - timing.start_time) if timing and timing.end_time else 0.0
        usage = getattr(st, "token_usage", None)
        in_tok = getattr(usage, "input_tokens", 0) if usage else 0
        out_tok = getattr(usage, "output_tokens", 0) if usage else 0
        err = str(st.error) if st.error else None
        calls = [c for c in (st.tool_calls or []) if c.name != "final_answer"]
        if not calls:
            steps.append({"tool": tool_from_error(err), "arguments": {}, "error": err, "duration_s": dur,
                          "input_tokens": in_tok, "output_tokens": out_tok})
        for j, c in enumerate(calls):  # token cost attributed to the first call of a step
            args = c.arguments if isinstance(c.arguments, dict) else {"raw": str(c.arguments)}
            steps.append({"tool": c.name, "arguments": args, "error": err, "duration_s": dur if j == 0 else 0.0,
                          "input_tokens": in_tok if j == 0 else 0, "output_tokens": out_tok if j == 0 else 0})
    return {
        "timestamp": started,
        "duration_s": ended - started,
        "final_answer": "" if answer is None else str(answer),
        "steps": steps,
        "run_error": run_error,
        "task_id": task.task_id,
        "task_kind": task.kind,
        "prompt": task.prompt,
        "expected": task.answer,
        "success": score(task, answer) if answer is not None else False,
        "model_id": cond.model_id,
    }


# --------------------------------------------------------------------------- main loop


def run(
    out: str | Path,
    drift: DriftSpec,
    n: int = 400,
    drift_at: int = 200,
    model_id: str = DEFAULT_MODEL,
    api_base: str = "http://localhost:11434",
    num_ctx: int = 8192,
    temperature: float = 0.3,
    max_steps: int = 8,
    seed: int = 0,
    phoenix_project: str | None = None,
    log_every: int = 10,
) -> Path:
    from smolagents import ToolCallingAgent

    if phoenix_project:
        from openinference.instrumentation.smolagents import SmolagentsInstrumentor
        from phoenix.otel import register

        SmolagentsInstrumentor().instrument(tracer_provider=register(project_name=phoenix_project))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["episode_id"] for line in out.read_text().splitlines() if line.strip()}

    shop = Shop.generate(seed)
    base = Condition(model_id=model_id)
    drifted = drift.apply(base)
    task_rng = random.Random(seed + 1)
    models: dict[str, object] = {}
    t0 = time.time()

    with out.open("a") as f:
        for i in range(n):
            active = drift.kind != "none" and i >= drift_at
            cond = drifted if active else base
            episode_id = f"{drift.kind}-{seed}-{i:05d}"
            task = make_task(shop, task_rng, episode_id, cond.mix, cond.lang)  # always draw: keeps tasks aligned
            if episode_id in done:
                continue

            if cond.model_id not in models:
                models[cond.model_id] = make_model(cond.model_id, api_base, num_ctx, temperature)
            specs = apply_tool_changes(base_tool_specs(shop), cond, random.Random(seed * 100_003 + i))
            agent = ToolCallingAgent(
                tools=[to_smol_tool(s) for s in specs],
                model=models[cond.model_id],
                instructions=cond.instructions,
                max_steps=max_steps,
                verbosity_level=0,
            )
            started, answer, run_error = time.time(), None, None
            try:
                answer = agent.run(task.prompt)
            except Exception as e:  # max steps, generation errors, ...
                run_error = f"{type(e).__name__}: {e}"[:500]
            rec = episode_record(agent, task, cond, answer, started, time.time(), run_error)
            rec.update({"episode_id": episode_id, "index": i, "drift_kind": drift.kind,
                        "drift_active": active, "drift_at": drift_at if drift.kind != "none" else None})
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if log_every and (i + 1) % log_every == 0:
                rate = (time.time() - t0) / max(1, i + 1 - len(done))
                print(f"[{drift.kind}] {i + 1}/{n} episodes, ~{rate:.1f}s/episode", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drift", choices=KINDS, default="none")
    p.add_argument("--n", type=int, default=400, help="episodes in the stream")
    p.add_argument("--drift-at", type=int, default=200, help="episode index where drift starts")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--drift-model", default=DEFAULT_SWAP_MODEL, help="replacement model for --drift model_swap")
    p.add_argument("--api-base", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--failure-rate", type=float, default=0.3)
    p.add_argument("--phoenix-project", default=None, help="also send OpenInference traces to Phoenix")
    p.add_argument("--log-every", type=int, default=10, help="progress line every N episodes (0 = quiet)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    spec = DriftSpec(kind=a.drift, drift_model_id=a.drift_model if a.drift == "model_swap" else None,
                     failure_rate=a.failure_rate)
    path = run(a.out, spec, a.n, a.drift_at, a.model, a.api_base, a.num_ctx, a.temperature, a.max_steps, a.seed,
               a.phoenix_project, a.log_every)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

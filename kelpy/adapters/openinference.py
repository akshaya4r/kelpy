"""OpenInference spans -> Kelpy episodes.

This lets Kelpy read traces that teams already collect with OpenInference /
OpenTelemetry (Phoenix, Arize, and other OTel backends), instead of asking them
to re-instrument.

Input: a pandas DataFrame of spans, e.g. from Phoenix::

    import phoenix as px
    df = px.Client().get_spans_dataframe(project_name="kelpy-bench")

Best-effort: column names follow the Phoenix export
(``context.trace_id``, ``span_kind``, ``attributes.tool.name``, ...). If your
backend names them differently, pass a ``columns`` mapping.
"""

from __future__ import annotations

import pandas as pd

DEFAULT_COLUMNS = {
    "trace_id": "context.trace_id",
    "span_kind": "span_kind",
    "name": "name",
    "start": "start_time",
    "end": "end_time",
    "status": "status_code",
    "tool": "attributes.tool.name",
    "input_tokens": "attributes.llm.token_count.prompt",
    "output_tokens": "attributes.llm.token_count.completion",
    "output": "attributes.output.value",
    "parent": "parent_id",
}


def spans_to_episodes(df: pd.DataFrame, columns: dict[str, str] | None = None) -> list[dict]:
    c = {**DEFAULT_COLUMNS, **(columns or {})}
    get = lambda row, key: row[c[key]] if c[key] in row and pd.notna(row[c[key]]) else None  # noqa: E731

    episodes = []
    for trace_id, spans in df.groupby(c["trace_id"]):
        spans = spans.sort_values(c["start"])
        start = pd.to_datetime(spans[c["start"]]).min()
        end = pd.to_datetime(spans[c["end"]]).max()
        root = spans[spans[c["parent"]].isna()] if c["parent"] in spans else spans.iloc[:0]
        final = get(root.iloc[0], "output") if len(root) else None

        steps = []
        for _, s in spans.iterrows():
            kind = str(get(s, "span_kind") or "").upper()
            if kind not in ("TOOL", "LLM"):
                continue
            dur = (pd.to_datetime(s[c["end"]]) - pd.to_datetime(s[c["start"]])).total_seconds()
            steps.append(
                {
                    "tool": (get(s, "tool") or get(s, "name")) if kind == "TOOL" else None,
                    "arguments": {},
                    "error": "error" if str(get(s, "status") or "").upper() == "ERROR" else None,
                    "duration_s": dur,
                    "input_tokens": int(get(s, "input_tokens") or 0),
                    "output_tokens": int(get(s, "output_tokens") or 0),
                }
            )
        episodes.append(
            {
                "episode_id": str(trace_id),
                "timestamp": start.timestamp(),
                "duration_s": (end - start).total_seconds(),
                "final_answer": str(final or ""),
                "steps": steps,
            }
        )
    return sorted(episodes, key=lambda e: e["timestamp"])

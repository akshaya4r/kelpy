"""A scripted stand-in for an LLM, so the whole pipeline can be tested without
a model server. Not a benchmark subject: its behaviour is trivially simple.

variant "a": look up one fact, answer.
variant "b": same, but double-checks with a second identical call (a stand-in
for a different model's habits, used to test model_swap detection end to end).
"""

from __future__ import annotations

import json
import re
import uuid

from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole, Model
from smolagents.monitoring import TokenUsage


def _text(msg) -> str:
    c = msg.content if hasattr(msg, "content") else msg.get("content")
    if isinstance(c, list):
        return " ".join(part.get("text", "") for part in c if isinstance(part, dict))
    return str(c or "")


class ScriptedModel(Model):
    def __init__(self, variant: str = "a", **kwargs):
        super().__init__(model_id=f"fake:{variant}", **kwargs)
        self.variant = variant

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        roles = [getattr(m, "role", None) or m.get("role") for m in messages]
        n_obs = sum(1 for r in roles if r in (MessageRole.TOOL_RESPONSE, "tool-response"))
        task = next((_text(m) for m in messages if (getattr(m, "role", None) or m.get("role")) in (MessageRole.USER, "user")), "")
        needed = 2 if self.variant == "b" else 1

        if n_obs < needed:
            oid = re.search(r"O\d{5}", task)
            email = re.search(r"[\w.]+@example\.com", task)
            if oid:
                name, args = "get_order", {"order_id": oid.group(0)}
            elif email:
                name, args = "find_customer", {"email": email.group(0)}
            else:
                name, args = "calculator", {"expression": "1+1"}
        else:
            last_obs = _text(messages[-1])
            name, args = "final_answer", {"answer": self._answer(last_obs)}

        call = ChatMessageToolCall(function=ChatMessageToolCallFunction(name=name, arguments=args),
                                   id=f"call_{uuid.uuid4().hex[:8]}", type="function")
        return ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=[call],
                           token_usage=TokenUsage(input_tokens=200 + 50 * n_obs, output_tokens=20))

    @staticmethod
    def _answer(observation: str) -> str:
        m = re.search(r"\{.*\}", observation, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                return str(d.get("status") or d.get("tier") or d)
            except json.JSONDecodeError:
                pass
        return observation[:100]

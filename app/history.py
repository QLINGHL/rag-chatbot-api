"""Multi-turn conversation history for the chat endpoint.

History lives only in memory, one record per tenant (tenant isolation
matches the Qdrant collections: a tenant never sees another tenant's
turns). Each stored turn is one user question + the assistant answer that
followed it. Only the most recent ``max_turns`` turns are kept; older
turns are dropped so the prompt cannot grow without bound.

Two ways a caller supplies history:

* Server-side memory (default): the API records every ``/chat`` turn for
  the tenant and reuses the last ``max_turns`` turns on the next call.
  Turn it off globally with ``CHAT_HISTORY_ENABLED=0`` or per request
  with ``"history_enabled": false``.
* Explicit ``"history"`` on the request: a list of ``{"role", "content"}``
  messages that replaces the stored history for that one call (the new
  turn is still recorded in server memory when memory is enabled).

The offline extractive answer is unaffected by history — history only
enters the prompt sent to the LLM, so a caller without an API key sees
the same answer with or without prior turns.
"""

import threading
from typing import Dict, List

MAX_MESSAGE_CHARS = 4000


def trim_history(messages: List[Dict], max_turns: int) -> List[Dict]:
    """Keep only the most recent ``max_turns`` turns.

    A turn is one user message + the assistant reply that followed it.
    If the window cuts a turn in half (a leading assistant message with
    no user message before it), the orphan reply is dropped.
    """
    if max_turns < 1:
        return []
    window = list(messages[-2 * max_turns :])
    while window and window[0].get("role") != "user":
        window.pop(0)
    return window


def format_history(messages: List[Dict]) -> str:
    """Render history as a plain-text transcript for the LLM prompt."""
    lines = []
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


class ConversationHistory:
    """Thread-safe per-tenant store of recent chat turns (in memory)."""

    def __init__(self, max_turns: int = 4):
        self._max_turns = max_turns
        self._store: Dict[str, List[Dict]] = {}
        self._lock = threading.Lock()

    def add(self, tenant_id: str, question: str, answer: str) -> None:
        with self._lock:
            turns = self._store.setdefault(tenant_id, [])
            turns.append({"role": "user", "content": question})
            turns.append({"role": "assistant", "content": answer})
            self._store[tenant_id] = trim_history(turns, self._max_turns)

    def get(self, tenant_id: str) -> List[Dict]:
        with self._lock:
            return list(self._store.get(tenant_id, []))

    def turns(self, tenant_id: str) -> int:
        return sum(
            1 for msg in self.get(tenant_id) if msg["role"] == "user"
        )

    def clear(self, tenant_id: str) -> int:
        """Drop a tenant's history; returns the number of turns removed."""
        with self._lock:
            turns = self._store.pop(tenant_id, [])
            return sum(1 for msg in turns if msg["role"] == "user")

    def clear_all(self) -> None:
        with self._lock:
            self._store.clear()

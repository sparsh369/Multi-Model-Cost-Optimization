"""
End-user example: how an application integrates with the gateway via SDK.

Run with the gateway already started (`docker compose up`) or pass
`in_process=True` to skip the network hop.
"""
from __future__ import annotations

from app.sdk import OptimizedLLM


def remote_demo() -> None:
    llm = OptimizedLLM(base_url="http://localhost:8000")
    r = llm.generate("Why is the sky blue?")
    print(f"[REMOTE]  model={r.model_used:<25} tier={r.tier:<8} cost=${r.estimated_cost:.6f}")
    print(f"          response: {r.response[:200]}")


def chat_demo() -> None:
    llm = OptimizedLLM(base_url="http://localhost:8000")
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Summarise the CAP theorem in three bullets."},
    ]
    r = llm.chat(messages)
    print(f"[CHAT]    model={r.model_used:<25} tier={r.tier:<8} cost=${r.estimated_cost:.6f}")
    print(f"          response: {r.response[:300]}")


def in_process_demo() -> None:
    """
    Skip the HTTP layer entirely — run the LangGraph workflow in the same
    process. Useful for scripts and tests.
    """
    llm = OptimizedLLM(in_process=True)
    r = llm.generate("Hello!")
    print(f"[INPROC]  model={r.model_used:<25} tier={r.tier:<8} cost=${r.estimated_cost:.6f}")


if __name__ == "__main__":
    remote_demo()
    chat_demo()
    in_process_demo()

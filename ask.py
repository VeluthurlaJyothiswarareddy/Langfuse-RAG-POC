"""Ask questions in the terminal. Each run is one Langfuse session.

    uv run ask.py                                 interactive
    uv run ask.py "How much annual leave?"        one question
"""

import sys
import uuid

from langfuse import get_client, propagate_attributes

from rag import RAG, require_env


def ask(rag: RAG, question: str, session_id: str) -> None:
    langfuse = get_client()
    with propagate_attributes(session_id=session_id, user_id="demo-user", tags=["rag-poc"]):
        result = rag.answer(question)
    print(f"\n{result['answer']}\nRetrieved from: {', '.join(result['sources'])}")
    print(f"Trace: {langfuse.get_trace_url(trace_id=result['trace_id'])}")

    if sys.stdin.isatty():
        vote = input("Helpful? [y/n, Enter to skip] ").strip().lower()
        if vote in ("y", "n"):
            langfuse.create_score(
                trace_id=result["trace_id"],
                name="user-feedback",
                value=1 if vote == "y" else 0,
                data_type="BOOLEAN",
            )


def main() -> None:
    require_env()
    session_id = f"cli-{uuid.uuid4().hex[:8]}"
    try:
        rag = RAG()
        if len(sys.argv) > 1:
            ask(rag, " ".join(sys.argv[1:]), session_id)
            return
        while question := input("\nQuestion (Enter to quit): ").strip():
            ask(rag, question, session_id)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        # Traces are sent in the background; without this a short script can exit first.
        get_client().flush()


if __name__ == "__main__":
    main()

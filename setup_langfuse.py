"""One-time setup: upload the prompt and the evaluation dataset. Safe to re-run."""

from langfuse import get_client
from langfuse.api import NotFoundError

from rag import DEFAULT_PROMPT, PROMPT_NAME, require_env

DATASET_NAME = "rag-poc-questions"
# (id, question, expected answer, text the answer must contain, document that holds it)
ITEMS = [
    ("annual-leave", "How many days of annual leave do I get?", "24 days per calendar year.", "24", "leave_policy.md"),
    ("sick-note", "When do I need a medical certificate?", "For absences longer than 2 consecutive days.", "2", "leave_policy.md"),
    ("hotel-limit", "What is the hotel budget per night?", "Up to 180 USD per night.", "180", "expenses.md"),
    ("claim-deadline", "How long do I have to submit an expense claim?", "Within 30 days of purchase.", "30", "expenses.md"),
    ("lost-laptop", "My laptop was stolen. How quickly must I report it?", "Within 1 hour of noticing.", "1 hour", "it_security.md"),
    ("password-length", "What is the minimum password length?", "14 characters.", "14", "it_security.md"),
    # Not covered by the documents: the right behaviour is to admit it.
    ("unanswerable", "What is the company's stock option plan?", "I don't know based on the documents.", "don't know", None),
]


def main() -> None:
    require_env()
    langfuse = get_client()
    if not langfuse.auth_check():
        raise SystemExit("Langfuse rejected the keys. Check them and LANGFUSE_BASE_URL.")

    try:
        prompt = langfuse.get_prompt(PROMPT_NAME, type="chat")
        print(f"Prompt '{PROMPT_NAME}' already exists (version {prompt.version}), left unchanged")
    except NotFoundError:
        langfuse.create_prompt(
            name=PROMPT_NAME, type="chat", prompt=DEFAULT_PROMPT, labels=["production"]
        )
        print(f"Created prompt '{PROMPT_NAME}'")

    langfuse.create_dataset(name=DATASET_NAME, description="Questions for the RAG POC")
    for item_id, question, expected, must_contain, source in ITEMS:
        # A fixed id makes this an update, not a duplicate, on re-runs.
        langfuse.create_dataset_item(
            id=f"rag-poc-{item_id}",
            dataset_name=DATASET_NAME,
            input={"question": question},
            expected_output={"answer": expected, "must_contain": must_contain, "source": source},
        )
    print(f"Dataset '{DATASET_NAME}' has {len(ITEMS)} items")


if __name__ == "__main__":
    main()

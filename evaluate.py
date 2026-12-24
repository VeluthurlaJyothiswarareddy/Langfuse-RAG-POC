"""Run the dataset through the RAG app and score the results in Langfuse.

    uv run evaluate.py "baseline"

Change the prompt, model or top_k, run again under another name, and compare the runs.
"""

import json
import sys

from langfuse import Evaluation, get_client
from langfuse.openai import OpenAI

from rag import RAG, require_env
from setup_langfuse import DATASET_NAME


def contains_expected(*, output, expected_output, **kwargs) -> Evaluation:
    """Code check: does the answer contain the key fact?"""
    answer = output["answer"].lower().replace("\u2019", "'")
    return Evaluation(
        name="contains-expected", value=float(expected_output["must_contain"].lower() in answer)
    )


def retrieval_hit(*, output, expected_output, **kwargs) -> Evaluation | list:
    """Code check: was the right document retrieved? Skipped for unanswerable questions."""
    if not expected_output["source"]:
        return []
    return Evaluation(
        name="retrieval-hit", value=float(expected_output["source"] in output["sources"])
    )


def make_judge(client: OpenAI, model: str):
    def groundedness(*, input, output, **kwargs) -> Evaluation:
        """LLM check: is every claim supported by the retrieved context?"""
        response = client.chat.completions.create(
            model=model,
            name="judge-groundedness",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Decide whether every claim in the answer is supported by the context. "
                        "An answer that says it does not know is grounded. "
                        'Reply as JSON: {"reason": "<one sentence>", "grounded": true or false}'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {input['question']}\n\nContext:\n{output['context']}\n\n"
                        f"Answer: {output['answer']}"
                    ),
                },
            ],
        )
        verdict = json.loads(response.choices[0].message.content)
        return Evaluation(
            name="groundedness",
            value=float(verdict["grounded"] is True),
            comment=verdict.get("reason"),
        )

    return groundedness


def averages(*, item_results, **kwargs) -> list[Evaluation]:
    """Average each score over the whole run."""
    values: dict[str, list[float]] = {}
    for result in item_results:
        for evaluation in result.evaluations:
            values.setdefault(evaluation.name, []).append(evaluation.value)
    return [Evaluation(name=f"avg-{k}", value=sum(v) / len(v)) for k, v in values.items()]


def main() -> None:
    require_env()
    langfuse = get_client()
    dataset = langfuse.get_dataset(DATASET_NAME)
    rag = RAG()

    result = dataset.run_experiment(
        name=sys.argv[1] if len(sys.argv) > 1 else "rag-poc",
        task=lambda *, item, **kwargs: rag.answer(item.input["question"]),
        evaluators=[contains_expected, retrieval_hit, make_judge(rag.client, rag.chat_model)],
        run_evaluators=[averages],
        max_concurrency=3,
        metadata={"model": rag.chat_model, "top_k": str(rag.top_k)},
    )
    langfuse.flush()

    for item in result.item_results:
        scores = ", ".join(f"{e.name}={e.value:.0f}" for e in item.evaluations)
        print(f"- {item.item.input['question']}\n    {item.output['answer']}\n    {scores}")
    print()
    for evaluation in result.run_evaluations:
        print(f"{evaluation.name}: {evaluation.value:.2f}")
    # Failed items are dropped from the results, so say so instead of hiding it.
    print(f"Completed {len(result.item_results)} of {len(dataset.items)} items")
    print(f"Compare runs: {result.experiment_url}")


if __name__ == "__main__":
    main()

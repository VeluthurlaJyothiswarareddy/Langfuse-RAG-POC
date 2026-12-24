"""Offline tests: OpenAI is faked and spans are kept in memory, so no keys are needed."""

import json
import re
import sys
from pathlib import Path

import httpx
import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

sys.path.insert(0, str(Path(__file__).parent.parent))

import evaluate
from langfuse.openai import OpenAI
from rag import RAG, load_chunks, make_client

VOCAB = sorted({w for c in load_chunks() for w in re.findall(r"\w+", c.text.lower())})


def fake_openai(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if request.url.path.endswith("/embeddings"):
        # Bag-of-words vectors: enough for similar texts to match.
        data = []
        for i, text in enumerate(body["input"]):
            words = re.findall(r"\w+", text.lower())
            vector = [float(words.count(w)) + 1e-6 for w in VOCAB]
            data.append({"object": "embedding", "index": i, "embedding": vector})
        usage = {"prompt_tokens": 5, "total_tokens": 5}
        return httpx.Response(
            200, json={"object": "list", "data": data, "model": body["model"], "usage": usage}
        )
    judging = "response_format" in body
    content = '{"reason": "ok", "grounded": true}' if judging else "You get 24 days."
    return httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
    })


@pytest.fixture(scope="module")
def env():
    exporter = InMemorySpanExporter()
    langfuse = Langfuse(
        public_key="pk-lf-test", secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",  # unreachable: forces the prompt fallback
        span_exporter=exporter,
    )
    client = OpenAI(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(fake_openai))
    )
    return RAG(client=client), langfuse, exporter


def test_chunks():
    chunks = load_chunks()
    assert len(chunks) == 9
    assert chunks[0].text.startswith("Expense Policy - Submitting claims")


@pytest.mark.parametrize("endpoint", [
    "https://demo.openai.azure.com",
    "https://demo.openai.azure.com/openai/deployments/x/chat/completions?api-version=1",
])
def test_azure_endpoint(monkeypatch, endpoint):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", endpoint)
    client = make_client(api_key="test")
    assert str(client.base_url) == "https://demo.openai.azure.com/openai/v1/"


def test_retrieves_right_document(env):
    rag, _, _ = env
    hits = rag.retrieve("What is the hotel cost per night?")
    assert hits[0]["source"] == "expenses.md"
    assert len(hits) == 3


def test_trace_structure(env):
    rag, langfuse, exporter = env
    langfuse.flush()
    exporter.clear()
    result = rag.answer("How many days of annual leave?")
    langfuse.flush()

    assert result["answer"] == "You get 24 days."
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"rag-answer", "retrieve", "embed-query", "generate-answer"}
    root = spans["rag-answer"]
    assert root.parent is None
    assert format(root.context.trace_id, "032x") == result["trace_id"]
    assert spans["retrieve"].parent.span_id == root.context.span_id
    assert spans["generate-answer"].parent.span_id == root.context.span_id
    assert spans["embed-query"].parent.span_id == spans["retrieve"].context.span_id
    kinds = {n: s.attributes["langfuse.observation.type"] for n, s in spans.items()}
    assert kinds == {"rag-answer": "chain", "retrieve": "retriever",
                     "embed-query": "embedding", "generate-answer": "generation"}
    assert "50" in spans["generate-answer"].attributes["langfuse.observation.usage_details"]


def test_experiment_and_evaluators(env):
    rag, langfuse, _ = env
    result = langfuse.run_experiment(
        name="test",
        data=[
            {"input": {"question": "How many days of annual leave?"},
             "expected_output": {"must_contain": "24", "source": "leave_policy.md"}},
            {"input": {"question": "Stock options?"},
             "expected_output": {"must_contain": "don't know", "source": None}},
        ],
        task=lambda *, item, **kwargs: rag.answer(item["input"]["question"]),
        evaluators=[evaluate.contains_expected, evaluate.retrieval_hit,
                    evaluate.make_judge(rag.client, rag.chat_model)],
        run_evaluators=[evaluate.averages],
    )
    assert len(result.item_results) == 2
    averages = {e.name: e.value for e in result.run_evaluations}
    assert averages == {"avg-contains-expected": 0.5, "avg-retrieval-hit": 1.0,
                        "avg-groundedness": 1.0}

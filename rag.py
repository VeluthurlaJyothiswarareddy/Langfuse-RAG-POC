"""A small RAG pipeline in which every step is traced to Langfuse.

Trace structure for one question:

    rag-answer            (chain)
    |- retrieve           (retriever)
    |  `- embed query     (embedding, created by the OpenAI wrapper)
    `- generate-answer    (generation, created by the OpenAI wrapper)
"""

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from dotenv import load_dotenv
from langfuse import get_client, observe

# Drop-in replacement for `openai`: records model, tokens, cost and latency.
from langfuse.openai import OpenAI

ROOT = Path(__file__).parent
# Explicit path: without it, dotenv searches parent folders and may load another project's .env.
load_dotenv(ROOT / ".env")

PROMPT_NAME = "rag-answer"
# Source of truth is Langfuse. This copy seeds it and is the fallback if it is unreachable.
DEFAULT_PROMPT = [
    {
        "role": "system",
        "content": (
            "You answer employee questions using only the context below.\n"
            "If the context does not contain the answer, reply exactly: "
            "I don't know based on the documents.\n"
            "Be concise.\n\nContext:\n{{context}}"
        ),
    },
    {"role": "user", "content": "{{question}}"},
]


def require_env() -> None:
    """Stop with a clear message if any API key is missing."""
    names = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OPENAI_API_KEY")
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise SystemExit(f"Missing in {ROOT / '.env'}: {', '.join(missing)}")
    # Keys from platform.openai.com start with "sk-"; Azure keys do not.
    if not os.environ["OPENAI_API_KEY"].startswith("sk-") and not os.getenv("AZURE_OPENAI_ENDPOINT"):
        raise SystemExit(
            f"OPENAI_API_KEY looks like an Azure key. Set AZURE_OPENAI_ENDPOINT in {ROOT / '.env'}"
        )


def make_client(**kwargs) -> OpenAI:
    """Use Azure OpenAI if AZURE_OPENAI_ENDPOINT is set, otherwise api.openai.com."""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    if endpoint:
        # Keep only the host, so the full "Target URI" from the Azure portal works too.
        # Azure's v1 API works with the standard client and needs no api-version.
        kwargs["base_url"] = f"https://{urlsplit(endpoint).netloc}/openai/v1/"
    return OpenAI(**kwargs)


@dataclass
class Chunk:
    source: str
    text: str


def load_chunks(folder: Path = ROOT / "docs") -> list[Chunk]:
    """Split each Markdown file into one chunk per '## ' section."""
    chunks = []
    for path in sorted(folder.glob("*.md")):
        title, *sections = path.read_text().split("\n## ")
        title = title.strip().removeprefix("# ")
        for section in sections:
            chunks.append(Chunk(path.name, f"{title} - {section.strip()}"))
    return chunks


class RAG:
    def __init__(self, client: OpenAI | None = None, top_k: int = 3):
        self.client = client or make_client()
        self.top_k = top_k
        self.chat_model = os.getenv("CHAT_MODEL") or "gpt-4o-mini"
        self.embedding_model = os.getenv("EMBEDDING_MODEL") or "text-embedding-3-small"
        self.chunks = load_chunks()
        self.vectors = self._build_index()

    def _embed(self, texts: list[str], name: str) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self.embedding_model, input=texts, name=name
        )
        vectors = np.array([item.embedding for item in response.data])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    @observe(name="build-index", capture_input=False, capture_output=False)
    def _build_index(self) -> np.ndarray:
        return self._embed([chunk.text for chunk in self.chunks], "embed-documents")

    # capture_input is off because the arguments include `self`; input is set by hand.
    @observe(name="retrieve", as_type="retriever", capture_input=False)
    def retrieve(self, question: str) -> list[dict]:
        get_client().update_current_span(input=question)
        scores = self.vectors @ self._embed([question], "embed-query")[0]
        best = np.argsort(scores)[::-1][: self.top_k]
        return [
            {
                "source": self.chunks[i].source,
                "score": round(float(scores[i]), 4),
                "text": self.chunks[i].text,
            }
            for i in best
        ]

    @observe(name="rag-answer", as_type="chain", capture_input=False)
    def answer(self, question: str) -> dict:
        langfuse = get_client()
        langfuse.update_current_span(input=question)

        hits = self.retrieve(question)
        context = "\n\n".join(f"[{hit['source']}] {hit['text']}" for hit in hits)

        prompt = langfuse.get_prompt(PROMPT_NAME, type="chat", fallback=DEFAULT_PROMPT)
        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=prompt.compile(context=context, question=question),
            name="generate-answer",
            langfuse_prompt=prompt,  # links this generation to the prompt version
        )
        return {
            "answer": response.choices[0].message.content,
            "sources": list(dict.fromkeys(hit["source"] for hit in hits)),
            "context": context,
            "trace_id": langfuse.get_current_trace_id(),
        }

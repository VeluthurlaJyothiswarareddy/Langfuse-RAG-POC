# Langfuse RAG POC

A question-answering app over three sample HR/IT documents, instrumented with Langfuse.

## Setup

1. Create a project at https://cloud.langfuse.com and generate API keys (Project Settings > API Keys).
2. Fill in `.env` with the Langfuse keys, the base URL for your region, and your OpenAI key.
   For Azure OpenAI, also set `AZURE_OPENAI_ENDPOINT`, and set `CHAT_MODEL` and `EMBEDDING_MODEL` to
   your deployment names.
3. Run:

```bash
uv sync
uv run setup_langfuse.py          # upload the prompt and dataset (once)
uv run ask.py                     # ask questions, rate the answers
uv run evaluate.py baseline       # score the app on the dataset
uv run pytest                     # offline tests, no keys needed
```

## What to look at in Langfuse

| Feature | Where | Produced by |
|---|---|---|
| Nested trace with latency, tokens, cost | Tracing | `rag.py` |
| Conversation grouping | Sessions | `ask.py` |
| User feedback | Scores on a trace | `ask.py` |
| Versioned prompt | Prompts > `rag-answer` | `setup_langfuse.py` |
| Test questions and run comparison | Datasets > `rag-poc-questions` | `evaluate.py` |

## Demo: change a prompt without changing code

1. Run `uv run evaluate.py baseline`.
2. In Langfuse, create a new version of `rag-answer` and give it the `production` label.
3. Run `uv run evaluate.py new-prompt` and compare the two runs.

Prompts, questions, answers and document text are sent to Langfuse Cloud and OpenAI, so use only
sample data in this POC.

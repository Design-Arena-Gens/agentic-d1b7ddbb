# InsightAgent Engine

InsightAgent Engine is a modular, embeddable marketing analysis microservice powered by LangGraph. It accepts a natural-language request and a structured data source descriptor, orchestrates a team of AI agents, and produces structured insight payloads for downstream consumers.

## Features

- Declarative LangGraph workflow with specialized semantic mapping, insight synthesis, and validation agents.
- Pluggable LLM backends (OpenAI, Anthropic) with runtime configuration.
- Strict Pydantic v2 contracts for inputs, graph state, and outputs.
- Tool layer for semantic column resolution and formula execution over tabular datasets.
- FastAPI service and CLI entrypoints for flexible deployment targets.
- Docker-ready package for containerized environments.

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
cp .env.example .env
pytest
uvicorn insight_agent.main:app --reload
```

Set API credentials inside `.env`.

## Deployment

The included `Dockerfile` builds a minimal container that exposes the FastAPI service at port 8000.

```bash
docker build -t insight-agent-engine .
docker run -p 8000:8000 --env-file .env insight-agent-engine
```

## Tests

```bash
pytest
```

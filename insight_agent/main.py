from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .graph import run_graph
from .state import InsightAgentConfig, InsightRequest


def create_app() -> FastAPI:
    load_dotenv()
    app = FastAPI(title="InsightAgent Engine", version="1.0.0")

    @app.get("/")
    async def healthcheck():
        return {"status": "ok", "service": "InsightAgent Engine"}

    @app.post("/insights")
    async def generate_insights(request: InsightRequest):
        response = await asyncio.to_thread(run_graph, request, InsightAgentConfig())
        return JSONResponse(content=json.loads(response.model_dump_json()))

    return app


app = create_app()


def run_cli(args: Optional[list[str]] = None) -> None:
    load_dotenv()
    cli_args = args if args is not None else sys.argv[1:]
    if not cli_args:
        print("Usage: python -m insight_agent.main <request.json>", file=sys.stderr)
        raise SystemExit(1)
    path = Path(cli_args[0])
    payload = json.loads(path.read_text())
    request = InsightRequest.model_validate(payload)
    response = run_graph(request, InsightAgentConfig())
    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    run_cli()

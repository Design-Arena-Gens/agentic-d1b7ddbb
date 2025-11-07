from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .state import InsightGraphState


@dataclass
class RouterDecision:
    selected_tools: List[str]
    rationale: str


class RouterAgent:
    """Lightweight heuristic router until an LLM-based tool selector is configured."""

    def select_tools(self, state: InsightGraphState) -> RouterDecision:
        query = state.request.query.lower()
        tools: List[str] = []

        if any(term in query for term in ("trend", "growth", "change")):
            tools.append("growth_rate")
        if any(term in query for term in ("segment", "cohort", "category")):
            tools.append("segmentation")
        if any(term in query for term in ("compare", "vs", "benchmark")):
            tools.append("comparison")
        if "forecast" in query:
            tools.append("forecast")

        if not tools:
            tools.append("descriptive_stats")

        rationale = (
            "Selected tools via keyword heuristic to bootstrap routing "
            "prior to LLM-driven selection."
        )
        return RouterDecision(selected_tools=tools, rationale=rationale)

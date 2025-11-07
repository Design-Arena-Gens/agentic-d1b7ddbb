from __future__ import annotations

import difflib
from typing import Dict, Iterable, List, Tuple

from ..state import ColumnDescriptor, InsightGraphState


class SemanticMapperTool:
    def __init__(self) -> None:
        self._keyword_map = {
            "revenue": ["revenue", "sales", "turnover"],
            "spend": ["spend", "cost", "budget"],
            "impressions": ["impressions", "views"],
            "clicks": ["clicks", "ctr"],
            "conversions": ["conversions", "orders", "purchases"],
        }

    def _score(self, token: str, column: ColumnDescriptor) -> float:
        scores: List[float] = []
        column_name = column.name.lower()
        ratios = [
            difflib.SequenceMatcher(None, token, column_name).ratio(),
            max((difflib.SequenceMatcher(None, token, tag.lower()).ratio() for tag in column.semantic_tags), default=0),
        ]
        scores.extend(ratios)
        if token in column_name:
            scores.append(1.0)
        return max(scores) if scores else 0.0

    def map_requirements(
        self, requirements: Iterable[str], columns: List[ColumnDescriptor]
    ) -> Dict[str, str]:
        resolved: Dict[str, str] = {}
        for requirement in requirements:
            requirement_norm = requirement.lower()
            candidates: List[Tuple[str, float]] = []
            for column in columns:
                score = self._score(requirement_norm, column)
                candidates.append((column.name, score))
            candidates.sort(key=lambda item: item[1], reverse=True)
            for column_name, score in candidates:
                if score < 0.35:
                    continue
                if column_name in resolved.values():
                    continue
                resolved[requirement] = column_name
                break
        return resolved

    def infer_requirements(self, state: InsightGraphState) -> List[str]:
        query = state.request.query.lower()
        inferred: List[str] = []
        for canonical, aliases in self._keyword_map.items():
            if any(alias in query for alias in aliases):
                inferred.append(canonical)
        if "growth" in query or "trend" in query:
            inferred.extend(["date", "period"])
        return list(dict.fromkeys(inferred))

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List

import numpy as np
import pandas as pd

from ..state import InsightComputation, InsightGraphState


@dataclass
class ToolContext:
    state: InsightGraphState
    dataframe: pd.DataFrame | None


class FormulaAgentTool:
    def __init__(self) -> None:
        self._registry: Dict[str, Callable[[ToolContext], Iterable[InsightComputation]]] = {
            "growth_rate": self._growth_rate,
            "segmentation": self._segmentation,
            "comparison": self._comparison,
            "forecast": self._forecast,
            "descriptive_stats": self._descriptive_stats,
        }

    def run(self, state: InsightGraphState, selected_tools: Iterable[str]) -> List[InsightComputation]:
        df = self._to_dataframe(state)
        context = ToolContext(state=state, dataframe=df)
        computations: List[InsightComputation] = []
        for tool_name in selected_tools:
            handler = self._registry.get(tool_name)
            if not handler:
                continue
            try:
                computations.extend(handler(context))
            except Exception as exc:  # pragma: no cover - defensive
                computations.append(
                    InsightComputation(
                        name=tool_name,
                        description=f"Failed executing tool {tool_name}",
                        formula="n/a",
                        result=None,
                        rationale=str(exc),
                        confidence=0.0,
                    )
                )
        return computations

    def _to_dataframe(self, state: InsightGraphState) -> pd.DataFrame | None:
        rows = state.request.data_source.sample_rows
        if not rows:
            return None
        return pd.DataFrame(rows)

    def _growth_rate(self, context: ToolContext) -> Iterable[InsightComputation]:
        state = context.state
        df = context.dataframe
        metric_col = state.resolved_columns.get("revenue") or state.resolved_columns.get("spend")
        date_col = state.resolved_columns.get("date") or state.resolved_columns.get("period")

        if df is None or metric_col is None or date_col is None:
            yield InsightComputation(
                name="growth_rate",
                description="Insufficient data for growth rate; requires date and revenue columns.",
                formula="(latest - prior) / prior",
                result=None,
                rationale="Provide sample rows containing at least two periods.",
                confidence=0.1,
            )
            return

        frame = df[[date_col, metric_col]].dropna()
        frame = frame.sort_values(by=date_col)
        if len(frame) < 2:
            yield InsightComputation(
                name="growth_rate",
                description="Growth analysis requires at least two data points.",
                formula="(latest - prior) / prior",
                result=None,
                rationale="Add more historical data to compute period-over-period changes.",
                confidence=0.1,
            )
            return

        latest = frame.iloc[-1][metric_col]
        prior = frame.iloc[-2][metric_col]
        growth = (latest - prior) / prior if prior else np.nan

        yield InsightComputation(
            name="growth_rate",
            description=f"Growth rate of {metric_col} between last two periods.",
            formula=f"({metric_col}[-1] - {metric_col}[-2]) / {metric_col}[-2]",
            result=growth,
            rationale=f"Latest value {latest} vs prior {prior}.",
            confidence=0.6 if np.isfinite(growth) else 0.2,
        )

    def _segmentation(self, context: ToolContext) -> Iterable[InsightComputation]:
        state = context.state
        df = context.dataframe
        metric_col = (
            state.resolved_columns.get("revenue")
            or state.resolved_columns.get("conversions")
            or state.resolved_columns.get("spend")
        )
        segment_col = state.resolved_columns.get("segment") or state.resolved_columns.get("category")
        if df is None or metric_col is None or segment_col is None:
            yield InsightComputation(
                name="segmentation",
                description="Segment analysis requires metric and categorical columns.",
                formula="groupby(segment).sum(metric)",
                result=None,
                rationale="Ensure segment/category column is mapped.",
                confidence=0.1,
            )
            return
        grouped = df.groupby(segment_col)[metric_col].sum().sort_values(ascending=False)
        top_segment = grouped.index[0]
        top_value = grouped.iloc[0]
        yield InsightComputation(
            name="segmentation",
            description=f"Top-performing {segment_col} by {metric_col}.",
            formula=f"df.groupby('{segment_col}')['{metric_col}'].sum()",
            result=grouped.to_dict(),
            rationale=f"{top_segment} leads with {top_value}.",
            confidence=0.7,
        )

    def _comparison(self, context: ToolContext) -> Iterable[InsightComputation]:
        state = context.state
        df = context.dataframe
        metric = state.resolved_columns.get("revenue") or state.resolved_columns.get("spend")
        comparator = state.resolved_columns.get("segment") or state.resolved_columns.get("category")
        if df is None or metric is None or comparator is None:
            yield InsightComputation(
                name="comparison",
                description="Unable to compare segments without mapped metric & comparator columns.",
                formula="groupby comparator and compute mean metric",
                result=None,
                rationale="Provide sample rows with comparator columns.",
                confidence=0.1,
            )
            return
        grouped = df.groupby(comparator)[metric].mean()
        delta = grouped.max() - grouped.min()
        yield InsightComputation(
            name="comparison",
            description=f"Average {metric} by {comparator}.",
            formula=f"df.groupby('{comparator}')['{metric}'].mean()",
            result=grouped.to_dict(),
            rationale=f"Spread between best and worst performers is {delta:.2f}.",
            confidence=0.65,
        )

    def _forecast(self, context: ToolContext) -> Iterable[InsightComputation]:
        state = context.state
        df = context.dataframe
        metric_col = state.resolved_columns.get("revenue") or state.resolved_columns.get("spend")
        date_col = state.resolved_columns.get("date") or state.resolved_columns.get("period")
        if df is None or metric_col is None or date_col is None:
            yield InsightComputation(
                name="forecast",
                description="Simple forecast requires date and metric mapping.",
                formula="linear extrapolation",
                result=None,
                rationale="Include sample rows with sequential periods.",
                confidence=0.1,
            )
            return
        frame = df[[date_col, metric_col]].dropna()
        if len(frame) < 3:
            yield InsightComputation(
                name="forecast",
                description="Need at least three periods for forecast trend.",
                formula="linear regression",
                result=None,
                rationale="Provide more historical rows.",
                confidence=0.1,
            )
            return
        frame = frame.reset_index(drop=True)
        frame["t"] = frame.index
        coeffs = np.polyfit(frame["t"], frame[metric_col], 1)
        next_t = frame["t"].iloc[-1] + 1
        forecast_value = np.polyval(coeffs, next_t)
        yield InsightComputation(
            name="forecast",
            description=f"Linear trend projection for next period {metric_col}.",
            formula="numpy.polyfit(t, metric, 1) -> polyval(next_t)",
            result=float(forecast_value),
            rationale=f"Slope {coeffs[0]:.4f}, intercept {coeffs[1]:.2f}.",
            confidence=0.55,
        )

    def _descriptive_stats(self, context: ToolContext) -> Iterable[InsightComputation]:
        state = context.state
        df = context.dataframe
        if df is None:
            yield InsightComputation(
                name="descriptive_stats",
                description="No sample data provided; cannot compute descriptive stats.",
                formula="describe()",
                result=None,
                rationale="Include sample_rows in data source payload.",
                confidence=0.1,
            )
            return
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if not numeric_cols:
            yield InsightComputation(
                name="descriptive_stats",
                description="Dataset has no numeric columns.",
                formula="describe()",
                result=None,
                rationale="Provide numeric metrics for statistical summary.",
                confidence=0.1,
            )
            return
        summary = df[numeric_cols].describe().round(4).to_dict()
        yield InsightComputation(
            name="descriptive_stats",
            description="Descriptive statistics for numeric metrics.",
            formula="df[numeric_cols].describe()",
            result=summary,
            rationale="Provides baseline understanding of dataset distribution.",
            confidence=0.6,
        )

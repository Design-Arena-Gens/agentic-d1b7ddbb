from __future__ import annotations

from typing import Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from .router import RouterAgent
from .state import InsightAgentConfig, InsightGraphState, InsightMessage, InsightRequest, InsightResponse
from .tools import FormulaAgentTool, InsightValidator, SemanticMapperTool


class GraphContext(TypedDict, total=False):
    state: InsightGraphState
    selected_tools: List[str]
    issues: List[str]
    response: InsightResponse


def _ensure_state(payload: GraphContext | None) -> GraphContext:
    if payload is None:
        raise ValueError("Graph payload missing InsightGraphState.")
    if "state" not in payload:
        raise ValueError("Graph state not initialized.")
    return payload


def build_insight_graph(config: InsightAgentConfig) -> StateGraph[GraphContext]:
    semantic_mapper = SemanticMapperTool()
    router = RouterAgent()
    formula_tool = FormulaAgentTool()
    validator = InsightValidator()

    graph = StateGraph(GraphContext)

    def node_semantic(payload: GraphContext) -> GraphContext:
        context = _ensure_state(payload)
        state = context["state"]
        requirements = semantic_mapper.infer_requirements(state)
        resolved = semantic_mapper.map_requirements(requirements, state.request.data_source.columns)
        state.semantic_plan = requirements
        state.resolved_columns = {**state.resolved_columns, **resolved}
        state.messages.append(
            InsightMessage(
                role="system",
                content=f"Semantic requirements inferred: {requirements}",
                tags=["semantic"],
            )
        )
        context["state"] = state
        return context

    def node_router(payload: GraphContext) -> GraphContext:
        context = _ensure_state(payload)
        decision = router.select_tools(context["state"])
        context["selected_tools"] = decision.selected_tools
        context["state"].messages.append(
            InsightMessage(role="system", content=decision.rationale, tags=["router"])
        )
        return context

    def node_formula(payload: GraphContext) -> GraphContext:
        context = _ensure_state(payload)
        selected = context.get("selected_tools", [])
        computations = formula_tool.run(context["state"], selected)
        context["state"].computations.extend(computations)
        return context

    def node_validate(payload: GraphContext) -> GraphContext:
        context = _ensure_state(payload)
        valid, issues = validator.validate(context["state"], context["state"].computations)
        context["state"].computations = valid
        context["issues"] = issues
        return context

    def node_finalize(payload: GraphContext) -> GraphContext:
        context = _ensure_state(payload)
        state = context["state"]
        insights: List[str] = []
        for computation in state.computations:
            if isinstance(computation.result, dict):
                insights.append(f"{computation.description}: {computation.result}")
            else:
                insights.append(
                    f"{computation.description}: {computation.result} (confidence {computation.confidence:.2f})"
                )
        if issues := context.get("issues"):
            insights.append(f"Validation issues detected: {issues}")
        response = InsightResponse(
            query=state.request.query,
            insights=insights,
            resolved_columns=state.resolved_columns,
            computations=state.computations,
            metadata={"selected_tools": context.get("selected_tools", []), "issues": issues},
        )
        state.final_insights = insights
        context["state"] = state
        context["response"] = response
        return context

    graph.add_node("semantic", node_semantic)
    graph.add_node("router", node_router)
    graph.add_node("formula", node_formula)
    graph.add_node("validate", node_validate)
    graph.add_node("finalize", node_finalize)

    graph.add_edge(START, "semantic")
    graph.add_edge("semantic", "router")
    graph.add_edge("router", "formula")
    graph.add_edge("formula", "validate")
    graph.add_edge("validate", "finalize")
    graph.add_edge("finalize", END)

    return graph


def run_graph(request: InsightRequest, config: InsightAgentConfig | None = None) -> InsightResponse:
    config = config or InsightAgentConfig()
    graph = build_insight_graph(config)
    initial_state = InsightGraphState(request=request)
    payload: GraphContext = {"state": initial_state}
    compiled = graph.compile()
    result: GraphContext = compiled.invoke(payload)
    response = result.get("response")
    if not response:
        raise RuntimeError("Pipeline completed without response.")
    return response

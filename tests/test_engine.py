from insight_agent.graph import run_graph
from insight_agent.state import (
    ColumnDescriptor,
    DataSourceSchema,
    InsightRequest,
)


def test_run_graph_basic():
    schema = DataSourceSchema(
        identifier="marketing_dataset",
        columns=[
            ColumnDescriptor(name="period", semantic_tags=["date"]),
            ColumnDescriptor(name="revenue", semantic_tags=["revenue"]),
            ColumnDescriptor(name="channel", semantic_tags=["segment"]),
        ],
        sample_rows=[
            {"period": "2024-01", "revenue": 100, "channel": "search"},
            {"period": "2024-02", "revenue": 130, "channel": "social"},
            {"period": "2024-03", "revenue": 160, "channel": "search"},
        ],
    )
    request = InsightRequest(query="Analyze revenue growth and key segments", data_source=schema)
    response = run_graph(request)

    assert response.query == request.query
    assert response.resolved_columns.get("revenue") == "revenue"
    assert any("growth" in insight.lower() for insight in response.insights)
    assert response.computations

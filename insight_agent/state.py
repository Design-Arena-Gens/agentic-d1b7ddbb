from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class ColumnDescriptor(BaseModel):
    name: str
    semantic_tags: List[str] = Field(default_factory=list)
    data_type: str = "string"
    sample_values: Optional[List[Any]] = None


class DataSourceSchema(BaseModel):
    identifier: str
    columns: List[ColumnDescriptor]
    row_count: Optional[int] = None
    sample_rows: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class LLMSettings(BaseModel):
    provider: LLMProvider = LLMProvider.OPENAI
    model: str = "gpt-4o-mini"
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(1024, ge=128, le=8192)
    timeout_seconds: int = 60


class InsightRequest(BaseModel):
    query: str = Field(..., min_length=3)
    data_source: DataSourceSchema
    llm: LLMSettings = LLMSettings()
    context: Dict[str, Any] = Field(default_factory=dict)


class InsightComputation(BaseModel):
    name: str
    description: str
    formula: str
    result: Optional[Any] = None
    rationale: Optional[str] = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class InsightMessage(BaseModel):
    role: str
    content: str
    tags: List[str] = Field(default_factory=list)


class InsightGraphState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    request: InsightRequest
    semantic_plan: List[str] = Field(default_factory=list)
    resolved_columns: Dict[str, str] = Field(default_factory=dict)
    computations: List[InsightComputation] = Field(default_factory=list)
    final_insights: List[str] = Field(default_factory=list)
    messages: List[InsightMessage] = Field(default_factory=list)


class InsightResponse(BaseModel):
    query: str
    insights: List[str]
    resolved_columns: Dict[str, str]
    computations: List[InsightComputation]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class InsightAgentConfig(BaseModel):
    llm_settings: LLMSettings = LLMSettings()
    allow_anthropic: bool = True
    allow_openai: bool = True
    max_steps: int = Field(8, ge=1, le=32)

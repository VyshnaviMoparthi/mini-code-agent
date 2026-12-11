"""Settings, loaded from environment variables prefixed with MINICODE_."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

ENV_PREFIX = "MINICODE_"
DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[2] / "docs" / "handbook"


class Settings(BaseModel):
    # Model: any OpenAI-compatible chat API with tool calling (OpenAI, Azure proxy, Ollama, vLLM).
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    model: str = "gpt-4o-mini"
    planner_model: str | None = None  # optional stronger model just for planning
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    http_timeout_s: float = Field(default=300.0, gt=0)  # local models can be slow
    http_max_retries: int = Field(default=3, ge=0, le=6)

    # Agent budgets
    max_agent_steps: int = Field(default=12, ge=1, le=50)
    max_review_rounds: int = Field(default=3, ge=1, le=10)
    max_total_tool_calls: int = Field(default=80, ge=1)

    # Tools
    docs_dir: Path = DEFAULT_DOCS_DIR
    command_timeout_s: float = Field(default=120.0, gt=0)
    runs_dir: Path = Path(".minicode/runs")

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if environ is None else environ)
        values: dict[str, object] = {
            name: env[f"{ENV_PREFIX}{name.upper()}"]
            for name in cls.model_fields
            if f"{ENV_PREFIX}{name.upper()}" in env
        }
        if "api_key" not in values and env.get("OPENAI_API_KEY"):
            values["api_key"] = env["OPENAI_API_KEY"]
        return cls.model_validate(values)

"""FastAPI HTTP server exposing the Strands Gemini 4 Hydrogen agent for Cloud Run."""

import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import create_agent, fetch_model_health

app = FastAPI(
    title="Medicare Outreach Strands Agent API",
    version="2.0.0",
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    response: str


@app.get("/health")
def health() -> dict[str, Any]:
    info: dict[str, Any] = {
        "status": "healthy",
        "gemini_model_id": os.getenv("GEMINI_MODEL_ID", "gemini-4-hydrogen"),
        "model_service_url": os.getenv("MODEL_SERVICE_URL", "http://127.0.0.1:8081"),
    }
    try:
        info["custom_model"] = fetch_model_health()
    except Exception as exc:
        info["custom_model"] = {"status": "unreachable", "detail": str(exc)}
    return info


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    strands_messages = [
        {"role": msg.role, "content": [{"text": msg.content}]}
        for msg in payload.history
        if msg.content.strip()
    ]
    try:
        agent = create_agent(messages=strands_messages)
        result = agent(payload.prompt)
        return ChatResponse(response=str(result))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

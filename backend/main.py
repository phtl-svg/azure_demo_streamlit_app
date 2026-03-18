# backend/main.py

import asyncio
import logging
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import settings
from .logging_config import configure_logging
from .graph import app_graph

# ============================================================
# Logging Setup
# ============================================================

configure_logging()

logger = logging.getLogger("realtime_ai_backend")

# ============================================================
# FastAPI App
# ============================================================

app = FastAPI(
    title="Real-Time AI Support Assistant API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)


# ============================================================
# Models
# ============================================================

class Query(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    request_id: str


# ============================================================
# Health Check (Production Standard)
# ============================================================

@app.get("/health")
async def health():
    return {"status": "ok"}


# ============================================================
# Chat Endpoint
# ============================================================

@app.post("/chat", response_model=ChatResponse)
async def chat(query: Query, request: Request):
    request_id = str(uuid.uuid4())
    logger.info("Request %s received", request_id)

    text = query.message.strip()

    # ---- Input Validation ----
    if not text:
        raise HTTPException(status_code=400, detail="Please enter a valid question.")

    if len(text) > settings.MAX_INPUT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Message too long (max {settings.MAX_INPUT_LENGTH} characters).",
        )

    # ---- Invoke Graph ----
    try:
        if hasattr(app_graph, "ainvoke"):
            result = await asyncio.wait_for(
                app_graph.ainvoke({"message": text}),
                timeout=settings.TIMEOUT_SECONDS,
            )
        else:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None, app_graph.invoke, {"message": text}
            )

    except asyncio.TimeoutError:
        logger.exception("Request %s timed out", request_id)
        raise HTTPException(
            status_code=504,
            detail="Processing timed out. Please try again.",
        )

    except Exception:
        logger.exception("Request %s failed internally", request_id)
        raise HTTPException(
            status_code=500,
            detail="Internal server error.",
        )

    # ---- Extract Response ----
    response_text: Optional[str] = None

    if isinstance(result, dict):
        response_text = result.get("response")
    else:
        response_text = getattr(result, "response", None)

    if not response_text:
        logger.error("Request %s returned empty response", request_id)
        raise HTTPException(
            status_code=500,
            detail="No response from model pipeline.",
        )

    logger.info("Request %s completed successfully", request_id)

    return ChatResponse(
        response=response_text,
        request_id=request_id,
    )

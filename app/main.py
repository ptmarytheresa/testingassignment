# app/main.py

import os
import sys
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from dotenv import load_dotenv
from openai import OpenAI
from app.schemas import ConceptRequest, ExplanationResponse
 
# ---------------- ENV ----------------
load_dotenv()

# ---------------- FastAPI App ----------------
app = FastAPI(
    title="AI Tutor API",
    description="AI Tutor with Cloud & Local Models",
    version="1.0.0"
)

# ---------------- Rate Limiting ----------------
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Too many requests"}
    )

# ---------------- Cloud Client (Gemini) ----------------
cloud_client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL")
)
CLOUD_MODEL = os.getenv("GEMINI_MODEL")

# ---------------- Local Client (Ollama) ----------------
try:
    local_client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama"
    )
    LOCAL_MODEL = "deepseek-r1:8b"
    local_client.models.list()
    LOCAL_READY = True
except Exception:
    LOCAL_READY = False

# ---------------- Utilities ----------------
def cloud_explain(concept: str) -> str:
    response = cloud_client.chat.completions.create(
        model=CLOUD_MODEL,
        messages=[{
            "role": "user",
            "content": f"Explain {concept} in Agentic AI clearly for a beginner."
        }]
    )
    return response.choices[0].message.content


def cloud_explain_stream(concept: str):
    stream = cloud_client.chat.completions.create(
        model=CLOUD_MODEL,
        messages=[{
            "role": "user",
            "content": f"Explain {concept} in Agentic AI clearly for a beginner."
        }],
        stream=True
    )
    for chunk in stream:
        text = chunk.choices[0].delta.content
        if text:
            yield text


def local_personalize(text: str) -> str:
    if not LOCAL_READY:
        raise HTTPException(status_code=503, detail="Local model not available")

    prompt = (
        "Rewrite this explanation as a fun, beginner-friendly analogy "
        "in under 4 sentences:\n\n" + text
    )

    response = local_client.chat.completions.create(
        model=LOCAL_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# ---------------- Endpoints ----------------

@app.get("/", summary="API Health")
def health():
    return {"status": "AI Tutor API is running"}


@app.post(
    "/explain",
    response_model=ExplanationResponse,
    summary="Cloud explanation",
)
@limiter.limit("3/minute")
def explain(request: Request, body: ConceptRequest):
    explanation = cloud_explain(body.concept)
    return {
        "model": "Gemini",
        "explanation": explanation
    }


@app.post(
    "/explain/stream",
    summary="Streaming explanation (SSE)",
)
@limiter.limit("3/minute")
def explain_stream(request: Request, body: ConceptRequest):
    return StreamingResponse(
        cloud_explain_stream(body.concept),
        media_type="text/plain"
    )


@app.post(
    "/personalize",
    response_model=ExplanationResponse,
    summary="Local personalization",
)
@limiter.limit("3/minute")
def personalize(request: Request, body: ConceptRequest):
    explanation = cloud_explain(body.concept)
    personalized = local_personalize(explanation)
    return {
        "model": "Llama 3.1 (Local)",
        "explanation": personalized
    }

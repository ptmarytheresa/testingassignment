# app/schemas.py

from pydantic import BaseModel, Field

class ConceptRequest(BaseModel):
    concept: str = Field(..., example="Agentic AI")


class ExplanationResponse(BaseModel):
    model: str
    explanation: str


class ErrorResponse(BaseModel):
    detail: str

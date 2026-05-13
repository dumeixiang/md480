from typing import List

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from .agent import CurriculumAgent  # your class file
import torch

app = FastAPI(
    title="Curriculum Architect API",
    description="Backend for generating personalized AI learning plans",
    version="1.0"
)

# Allow frontend (React/Vercel/localhost) to access backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # For dev: allow all. For prod: restrict.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Load the model *once*
# -----------------------------
MODEL_NAME = "mistralai/Mixtral-8x7B-Instruct-v0.1"

print("🔧 Loading CurriculumAgent...")
agent = CurriculumAgent(MODEL_NAME)
print("✅ Model loaded and ready.")

# -----------------------------
# Input schema for POST API
# -----------------------------

class PlanRequest(BaseModel):
    user_description: str
    weeks_to_expand: List[int] = [1]

# -----------------------------
# Main API endpoint
# -----------------------------
@app.post("/api/build_plan")
def build_plan(req: PlanRequest):
    """
    Takes a user description and returns:
      - brief  (BRIEF_JSON)
      - curriculum  (CURRICULUM_JSON)
      - weeks[week_number]  (WEEK_DETAIL_JSON for selected weeks)
    """
    try:
        result = agent.build_full_plan(
            req.user_description,
            weeks_to_expand=tuple(req.weeks_to_expand)
        )
        return result

    except Exception as e:
        return {
            "error": str(e),
            "message": "Failed to generate curriculum. Check backend logs."
        }

# -----------------------------
# Health check
# -----------------------------
@app.get("/api/health")
def health():
    return {"status": "ok"}

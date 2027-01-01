
import json
import logging
import os
from typing import Literal
from urllib.request import Request, urlopen

from datetime import date
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from supabase import create_client
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
logger = logging.getLogger(__name__)

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("Supabase URL or key is missing from .env")

# Connect to Supabase
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

app = FastAPI(title="AI Predictions API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:3000",
        "http://localhost:5500",
        "http://127.0.0.1",
        "http://127.0.0.1:5500",
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request models
class PredictionCreate(BaseModel):
    prediction: str = Field(min_length=1)
    confidence: int = Field(ge=50, le=100)
    check_date: date


class OutcomeUpdate(BaseModel):
    outcome: Literal["right", "wrong"]


def generate_ai_challenge(prediction: PredictionCreate) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    prompt = (
        "Give one short, specific reason this prediction might be wrong. "
        "Use one sentence and no introduction. "
        f"Prediction: {prediction.prediction}\n"
        f"Confidence: {prediction.confidence}%\n"
        f"Check date: {prediction.check_date.isoformat()}"
    )
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent",
        data=json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 80, "temperature": 0.4},
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )

    with urlopen(request, timeout=15) as response:
        result = json.loads(response.read().decode("utf-8"))

    text = " ".join(
        part.get("text", "").strip()
        for candidate in result.get("candidates", [])
        for part in candidate.get("content", {}).get("parts", [])
        if part.get("text", "").strip()
    ).strip()
    if not text:
        raise ValueError("Gemini returned no challenge text")
    return text


# 1. Create a prediction
@app.post("/predictions")
def create_prediction(data: PredictionCreate):
    try:
        result = supabase.table("predictions").insert(
            data.model_dump(mode="json")
        ).execute()

        saved_prediction = result.data[0]
        saved_prediction.setdefault("ai_challenge", None)

        try:
            challenge = generate_ai_challenge(data)
        except Exception:
            logger.exception("AI challenge generation failed; prediction was saved")
        else:
            try:
                supabase.table("predictions").update(
                    {"ai_challenge": challenge}
                ).eq("id", saved_prediction["id"]).execute()
                saved_prediction["ai_challenge"] = challenge
            except Exception:
                logger.exception("AI challenge could not be saved for prediction")

        return {
            "message": "Prediction created successfully",
            "data": [saved_prediction]
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# 2. Get all predictions (newest first)
@app.get("/predictions")
def get_predictions():
    try:
        result = (
            supabase.table("predictions")
            .select("*")
            .order("created_at", desc=True)
            .execute()
        )

        return result.data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 3. Update prediction outcome
@app.patch("/predictions/{prediction_id}")
def update_prediction(
    prediction_id: int,
    data: OutcomeUpdate
):
    try:
        result = (
            supabase.table("predictions")
            .update({"outcome": data.outcome})
            .eq("id", prediction_id)
            .select()
            .execute()
        )

        if not result.data:
            raise HTTPException(
                status_code=404,
                detail=f"Prediction with ID {prediction_id} not found"
            )

        return {
            "message": "Prediction updated successfully",
            "data": result.data
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# 4. Delete a prediction
@app.delete("/predictions/{prediction_id}")
def delete_prediction(prediction_id: int):
    try:
        result = (
            supabase.table("predictions")
            .delete()
            .eq("id", prediction_id)
            .select()
            .execute()
        )

        if not result.data:
            raise HTTPException(
                status_code=404,
                detail=f"Prediction with ID {prediction_id} not found"
            )

        return {
            "message": "Prediction deleted successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# 5. Get prediction statistics
@app.get("/stats")
def get_stats():
    try:
        result = (
            supabase.table("predictions")
            .select("outcome, confidence")
            .execute()
        )

        predictions = [
            prediction
            for prediction in result.data
            if isinstance(prediction, dict)
        ]

        total = len(predictions)

        pending = sum(
            1 for p in predictions if (p.get("outcome") or "pending") == "pending"
        )

        right = sum(
            1 for p in predictions if p.get("outcome") == "right"
        )

        wrong = sum(
            1 for p in predictions if p.get("outcome") == "wrong"
        )

        finished = right + wrong

        accuracy = (
            round((right / finished) * 100, 1)
            if finished > 0 else 0.0
        )

        finished_confidences = [
            p["confidence"]
            for p in predictions
            if p.get("outcome") in ("right", "wrong")
            and isinstance(p.get("confidence"), (int, float))
        ]

        average_confidence = (
            round(sum(finished_confidences) / finished, 1)
            if finished > 0 else 0.0
        )

        return {
            "total": total,
            "pending": pending,
            "right": right,
            "wrong": wrong,
            "accuracy": accuracy,
            "average_confidence": average_confidence
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

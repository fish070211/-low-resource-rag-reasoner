"""FastAPI backend for the low-resource retrieval-augmented reasoning system."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.data_loader import Benchmark
from src.pipeline import LowResourceReasoner, ReasoningConfig

app = FastAPI(title="Low-Resource RAG Multi-Hop Reasoning")
STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

BENCH = Benchmark()
CALIB, TEST = BENCH.split()
MODEL = LowResourceReasoner(BENCH, ReasoningConfig())
MODEL.fit(CALIB)
FEEDBACK = config.RESULTS_DIR / "feedback.jsonl"
FEEDBACK.parent.mkdir(parents=True, exist_ok=True)


class ReasonRequest(BaseModel):
    question: str
    language: str = "sw"
    question_en: str = ""
    mode: str = "full"


class FeedbackRequest(BaseModel):
    question: str
    language: str
    answer: str
    gold_answer: str = ""
    correct: int
    evidence_ok: int
    hallucination: int
    note: str = ""


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/meta")
def meta():
    samples = {}
    for lang in BENCH.raw["languages"]:
        qs = [q for q in TEST if q["language"] == lang][:4]
        samples[lang] = [
            {"question": q["question"], "question_en": q["question_en"]}
            for q in qs
        ]
    return {
        "languages": BENCH.raw["languages"],
        "samples": samples,
        "documents": len(BENCH.documents),
        "questions": len(BENCH.questions),
        "calibration_size": len(CALIB),
        "test_size": len(TEST),
    }


@app.post("/api/reason")
def reason(req: ReasonRequest):
    if req.mode == "bm25":
        res = MODEL.baseline_bm25(req.question, req.language, req.question_en)
        return {"mode": "bm25", "answer": res["answer"], "answer_en": res["answer_en"],
                "confidence": 0.0, "hallucination_risk": 1.0, "abstain": False,
                "path": [], "evidence": res["evidence"], "retrieval_top": [],
                "candidates": [], "timings": {}}
    if req.mode == "rag":
        res = MODEL.baseline_rag(req.question, req.language, req.question_en)
        return {"mode": "rag", "answer": res["answer"], "answer_en": res["answer_en"],
                "confidence": 0.0, "hallucination_risk": 1.0, "abstain": False,
                "path": [], "evidence": res["evidence"], "retrieval_top": [],
                "candidates": [], "timings": {}}
    res = MODEL.answer(req.question, req.language, req.question_en)
    res["mode"] = "full"
    return res


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    with FEEDBACK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(req.model_dump(), ensure_ascii=False) + "\n")
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

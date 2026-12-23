"""Generate a human-evaluation sheet and summarise annotated results.

Usage:
  python experiments/human_eval.py --make        # export sheet to results/human_eval_sheet.csv
  python experiments/human_eval.py --summarise   # summarise filled sheet
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.data_loader import Benchmark
from src.pipeline import LowResourceReasoner, ReasoningConfig

OUT = config.RESULTS_DIR
SHEET = OUT / "human_eval_sheet.csv"


def make_sheet(per_lang=8):
    bench = Benchmark()
    calib, test = bench.split()
    model = LowResourceReasoner(bench, ReasoningConfig())
    model.fit(calib)
    sampled = []
    for lang in bench.raw["languages"]:
        sampled.extend([q for q in test if q["language"] == lang][:per_lang])
    with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "question_id", "language", "question", "question_en", "gold_answer_en",
            "system_answer_en", "supporting_docs", "retrieved_docs",
            "hallucination_risk", "human_correct(1/0)", "human_evidence_ok(1/0)",
            "human_hallucination(1/0)", "annotator", "note",
        ])
        for q in sampled:
            res = model.answer(q["question"], q["language"], q["question_en"])
            w.writerow([
                q["id"], q["language"], q["question"], q["question_en"],
                q["answer_en"], res["answer_en"] or "",
                ";".join(q["supporting_docs"]), ";".join(res["evidence"]),
                res["hallucination_risk"], "", "", "", "", "",
            ])
    print("Wrote", SHEET, "with", len(sampled), "items")


def summarise():
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8-sig")))
    completed = [r for r in rows if r["human_correct(1/0)"].strip() != ""]
    if not completed:
        print("No filled rows yet. Please annotate human_correct / human_evidence_ok / human_hallucination.")
        return
    n = len(completed)
    correct = sum(float(r["human_correct(1/0)"]) for r in completed) / n
    evidence = sum(float(r["human_evidence_ok(1/0)"]) for r in completed) / n
    halluc = sum(float(r["human_hallucination(1/0)"]) for r in completed) / n
    auto_em = sum(float(r["system_answer_en"] == r["gold_answer_en"]) for r in completed) / n
    agree = sum(float((r["system_answer_en"] == r["gold_answer_en"]) ==
                      (float(r["human_correct(1/0)"]) >= 0.5)) for r in completed) / n
    summary = {
        "annotated": n, "human_correct": round(correct, 4),
        "human_evidence_ok": round(evidence, 4),
        "human_hallucination": round(halluc, 4),
        "auto_EM_on_subset": round(auto_em, 4),
        "human_auto_agreement": round(agree, 4),
    }
    (OUT / "human_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    if args.make or not args.summarise:
        make_sheet()
    if args.summarise:
        summarise()

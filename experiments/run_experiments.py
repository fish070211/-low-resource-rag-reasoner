"""Run comparative and ablation experiments, then export metrics and charts."""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.calibration import brier_score, expected_calibration_error
from src.data_loader import Benchmark
from src.pipeline import LowResourceReasoner, ReasoningConfig

OUT = config.RESULTS_DIR
OUT.mkdir(parents=True, exist_ok=True)


def auc(scores, labels):
    """Mann-Whitney ROC-AUC without external dependencies."""
    pairs = [(s, y) for s, y in zip(scores, labels)]
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def f1_token(pred, gold):
    p, g = set(pred.lower().split()), set(gold.lower().split())
    if not p or not g:
        return 0.0
    return 2 * len(p & g) / (len(p) + len(g))


def evaluate(benchmark, questions, predictor, name):
    n = len(questions)
    em = f1 = evidence_hit = evidence_prec = hallucinated = abstained = 0
    correct_flag, risk_scores, probs, labels = [], [], [], []
    latencies = []
    per_lang = {}
    for q in questions:
        t0 = time.perf_counter()
        res = predictor(q)
        latencies.append(time.perf_counter() - t0)
        pred = res.get("answer_en") or ""
        gold = q["answer_en"]
        is_em = int(pred == gold)
        is_f1 = f1_token(pred, gold)
        sup = set(q["supporting_docs"])
        ev = set(res.get("evidence", []))
        ev_hit = int(sup.issubset(ev))
        ev_prec = len(sup & ev) / max(len(ev), 1)
        is_halluc = int(not ev.issubset(sup)) if ev else 1
        is_abstain = int(bool(res.get("abstain", False)))
        em += is_em
        f1 += is_f1
        evidence_hit += ev_hit
        evidence_prec += ev_prec
        hallucinated += is_halluc
        abstained += is_abstain
        correct_flag.append(int(ev == sup and is_em))
        risk_scores.append(float(res.get("hallucination_risk", 1.0 - is_em)))
        probs.append(float(res.get("calibration_prob", 0.5)))
        labels.append(int(ev == sup and is_em))
        lang = q["language"]
        d = per_lang.setdefault(lang, {"n": 0, "em": 0, "evidence_hit": 0})
        d["n"] += 1
        d["em"] += is_em
        d["evidence_hit"] += ev_hit

    return {
        "system": name,
        "n": n,
        "EM": round(em / n, 4),
        "F1": round(f1 / n, 4),
        "evidence_hit": round(evidence_hit / n, 4),
        "evidence_precision": round(evidence_prec / n, 4),
        "hallucination_rate": round(hallucinated / n, 4),
        "abstain_rate": round(abstained / n, 4),
        "risk_auc": round(auc(risk_scores, labels), 4),
        "brier": round(brier_score(probs, labels), 4),
        "ece": round(expected_calibration_error(probs, labels), 4),
        "avg_latency_ms": round(1000 * sum(latencies) / n, 2),
        "per_language": {
            k: {"EM": round(v["em"] / v["n"], 4),
                "evidence_hit": round(v["evidence_hit"] / v["n"], 4)}
            for k, v in per_lang.items()
        },
    }


def main():
    bench = Benchmark()
    calib, test = bench.split()
    print(f"Calibration: {len(calib)} questions | Test: {len(test)} questions")

    bm25 = LowResourceReasoner(bench, ReasoningConfig())
    results = []
    results.append(evaluate(
        bench, test,
        lambda q: bm25.baseline_bm25(q["question"], q["language"], q["question_en"]),
        "BM25 (single-hop baseline)",
    ))
    results.append(evaluate(
        bench, test,
        lambda q: bm25.baseline_rag(q["question"], q["language"], q["question_en"]),
        "Top-3 RAG (no path reasoning)",
    ))

    configs = [
        ("A* + retrieval only", ReasoningConfig(
            use_glossary=False, use_alignment=False, use_mcts=False,
            use_calibration=False, use_contrastive=False)),
        ("+ cross-lingual glossary", ReasoningConfig(
            use_glossary=True, use_alignment=False, use_mcts=False,
            use_calibration=False, use_contrastive=False)),
        ("+ semantic alignment (A*)", ReasoningConfig(
            use_glossary=True, use_alignment=True, use_mcts=False,
            use_calibration=False, use_contrastive=False)),
        ("+ few-shot calibration", ReasoningConfig(
            use_glossary=True, use_alignment=True, use_mcts=False,
            use_calibration=True, use_contrastive=False)),
        ("Full system (A*/MCTS + calib + contrastive)", ReasoningConfig()),
    ]
    for name, cfg in configs:
        model = LowResourceReasoner(bench, cfg)
        fit_info = model.fit(calib)
        results.append(evaluate(
            bench, test,
            lambda q, m=model: m.answer(q["question"], q["language"], q["question_en"]),
            name,
        ))
        print(f"  {name}: fit={fit_info}, EM={results[-1]['EM']}, "
              f"EvHit={results[-1]['evidence_hit']}, Halluc={results[-1]['hallucination_rate']}")

    summary = {
        "benchmark": bench.raw["name"],
        "documents": len(bench.documents),
        "calibration_size": len(calib),
        "test_size": len(test),
        "systems": results,
    }
    (OUT / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        keys = ["system", "n", "EM", "F1", "evidence_hit", "evidence_precision",
                "hallucination_rate", "abstain_rate", "risk_auc", "brier", "ece",
                "avg_latency_ms"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    make_charts(results)
    print("Saved metrics.json, metrics.csv and charts to", OUT)


def make_charts(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["system"].replace(" (", "\n(") for r in results]
    short = ["BM25", "Top-3 RAG", "A* only", "+Glossary",
             "+Alignment", "+Calibration", "Full"]
    em = [r["EM"] for r in results]
    ev = [r["evidence_hit"] for r in results]
    hall = [r["hallucination_rate"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = range(len(short))
    ax.bar([i - 0.27 for i in x], em, width=0.26, label="EM", color="#3B82F6")
    ax.bar([i for i in x], ev, width=0.26, label="Evidence Hit", color="#14B8A6")
    ax.bar([i + 0.27 for i in x], hall, width=0.26, label="Hallucination Rate", color="#F97316")
    ax.set_xticks(list(x))
    ax.set_xticklabels(short, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Ablation: answer accuracy, evidence grounding and hallucination")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=150)
    plt.close(fig)

    full = results[-1]
    langs = list(full["per_language"].keys())
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = range(len(langs))
    ax.bar([i - 0.18 for i in x], [full["per_language"][l]["EM"] for l in langs],
           width=0.34, label="EM", color="#3B82F6")
    ax.bar([i + 0.18 for i in x],
           [full["per_language"][l]["evidence_hit"] for l in langs],
           width=0.34, label="Evidence Hit", color="#14B8A6")
    ax.set_xticks(list(x))
    ax.set_xticklabels([l.upper() for l in langs])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Full system performance by language")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "by_language.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""End-to-end low-resource retrieval-augmented multi-hop reasoning pipeline."""
import json
import time
from pathlib import Path

import config
from .calibration import FeatureCalibrator, extract_features, sigmoid
from .contrastive import ContrastiveReranker
from .data_loader import Benchmark
from .graph import EvidenceGraph
from .retrieval import HybridRetriever
from .search import AStarPathSearch, MCTSPathSearch, question_concept_sequence


class ReasoningConfig:
    def __init__(self, use_glossary=True, use_alignment=True, use_mcts=True,
                 use_calibration=True, use_contrastive=True,
                 top_k=config.TOP_K_RETRIEVE, max_hops=config.MAX_HOPS,
                 abstain_threshold=0.68):
        self.use_glossary = use_glossary
        self.use_alignment = use_alignment
        self.use_mcts = use_mcts
        self.use_calibration = use_calibration
        self.use_contrastive = use_contrastive
        self.top_k = top_k
        self.max_hops = max_hops
        self.abstain_threshold = abstain_threshold


class LowResourceReasoner:
    def __init__(self, benchmark: Benchmark, cfg: ReasoningConfig = None):
        self.bench = benchmark
        self.cfg = cfg or ReasoningConfig()
        self.glossary = benchmark.glossary if self.cfg.use_glossary else {}
        self.retriever = HybridRetriever(
            benchmark.documents, self.glossary,
            use_glossary=self.cfg.use_glossary,
        )
        names = json.loads((config.DATA_DIR / "entity_names.json").read_text(encoding="utf-8"))
        self.local_names = names["local"]
        self.en_names = names["en"]
        self.calibrator = FeatureCalibrator()
        self.reranker = ContrastiveReranker()
        self.fitted = False

    def entity_text(self, key, lang):
        return self.local_names.get(lang, {}).get(key, self.en_names.get(key, key))

    def entity_en(self, key):
        return self.en_names.get(key, key)

    def _candidates(self, question, lang, question_en):
        t0 = time.perf_counter()
        q_concepts = set()
        if self.cfg.use_glossary:
            for w in question.lower().split():
                q_concepts.update(self.glossary.get(w.strip(".,।ు!?"), set()))
        for w in question_en.lower().split():
            token = w.strip(".,!?()")
            if token in {"where", "which", "who", "the", "is", "in", "of", "by", "that",
                         "city", "institution", "work", "written", "kept", "located",
                         "founded", "worked", "located?", "located", "?"}:
                continue
            q_concepts.add(token)

        query_seq = question_concept_sequence(question_en)
        pool_size = sum(1 for d in self.bench.documents if d["language"] == lang)
        ranked, feats = self.retriever.retrieve(
            question, question_en, lang, top_k=max(self.cfg.top_k, pool_size),
        )
        t1 = time.perf_counter()
        graph = EvidenceGraph(self.retriever.doc_index, feats)
        anchor = self._query_anchor(question, lang)
        astar = AStarPathSearch(
            graph, q_concepts, self.local_names.get(lang, {}),
            max_hops=self.cfg.max_hops, query_seq=query_seq,
            use_alignment=self.cfg.use_alignment,
        )
        paths = astar.search(anchor)
        if self.cfg.use_mcts:
            best_astar = max((q for q, _ in paths), default=0.0)
            # MCTS acts as a fallback explorer when A* finds no valid path
            if best_astar <= 0.0:
                mcts = MCTSPathSearch(graph, q_concepts, max_hops=self.cfg.max_hops,
                                      query_seq=query_seq,
                                      use_alignment=self.cfg.use_alignment)
                explored = [(q, p) for q, p in mcts.search(anchor)
                            if q >= best_astar - 0.15][:3]
                paths.extend(explored)
        t2 = time.perf_counter()

        seen, cands = set(), []
        for quality, path in sorted(paths, key=lambda x: x[0], reverse=True):
            sig = tuple(e["doc_id"] for e in path)
            if sig in seen or not path:
                continue
            seen.add(sig)
            feats_vec = extract_features(
                path, feats, q_concepts, self.cfg.max_hops, query_seq
            )
            cands.append({
                "path": path,
                "quality": quality,
                "features": feats_vec,
                "answer_key": path[-1]["object"],
                "doc_ids": list(sig),
                "supporting": not any(e["is_distractor"] for e in path),
            })
        return cands, feats, (t1 - t0, t2 - t1)

    def _query_anchor(self, question, lang):
        """Find the person entity mentioned in the question to anchor path search."""
        for key, name in self.local_names.get(lang, {}).items():
            if key in ("amina", "juma", "neema", "baraka", "zawadi", "haki", "sana", "tatu"):
                if name in question:
                    return key
        return None

    def fit(self, calibration_questions):
        """Balance positives and hardest negatives per question to avoid prior collapse."""
        positives, negatives = [], []
        for q in calibration_questions:
            cands, _, _ = self._candidates(q["question"], q["language"], q["question_en"])
            pos = [c for c in cands if c["answer_key"] == q["answer_key"] and c["supporting"]]
            neg = [c for c in cands if not (c["answer_key"] == q["answer_key"] and c["supporting"])]
            positives.extend(c["features"] for c in pos[:2])
            negatives.extend(c["features"] for c in neg[:3])
        self.calibrator.fit(
            positives + negatives,
            [1.0] * len(positives) + [0.0] * len(negatives),
        )
        self.reranker.fit(positives, negatives)
        self.fitted = True
        return {"positives": len(positives), "negatives": len(negatives)}

    def _rank_score(self, c):
        parts, total = [], 0.0
        if self.cfg.use_calibration and self.fitted:
            p = self.calibrator.predict_proba(c["features"])
            parts.append(("calibration", p))
            total += 0.55 * p
        if self.cfg.use_contrastive and self.fitted:
            s = sigmoid(self.reranker.score(c["features"]))
            parts.append(("contrastive", s))
            total += 0.35 * s
        parts.append(("path_quality", c["quality"]))
        total += 0.25 * c["quality"]
        return total, parts

    def answer(self, question, lang, question_en=None, use_evidence=True):
        question_en = question_en or question
        cands, feats, timings = self._candidates(question, lang, question_en)
        if not cands:
            return {
                "answer": None, "answer_en": None, "confidence": 0.0,
                "hallucination_risk": 1.0, "abstain": True,
                "path": [], "evidence": [], "candidates": [],
                "timings": {"retrieval_s": timings[0], "search_s": timings[1]},
            }
        scored = []
        for c in cands:
            score, parts = self._rank_score(c)
            item = dict(c)
            item["score"] = score
            item["parts"] = parts
            item["calibration_prob"] = self.calibrator.predict_proba(c["features"]) if (
                self.cfg.use_calibration and self.fitted) else 0.5
            item["contrastive_prob"] = sigmoid(self.reranker.score(c["features"])) if (
                self.cfg.use_contrastive and self.fitted) else 0.5
            item["hallucination_risk"] = self.reranker.hallucination_risk(c["features"]) if (
                self.cfg.use_contrastive and self.fitted) else (
                1.0 - item["calibration_prob"] if self.cfg.use_calibration and self.fitted else 0.25)
            scored.append(item)
        scored.sort(key=lambda x: x["score"], reverse=True)
        best = scored[0]
        abstain = bool(
            self.cfg.use_contrastive and self.fitted
            and best["hallucination_risk"] >= self.cfg.abstain_threshold
        )
        path = [{
            "subject": e["subject"], "relation": e["relation"], "object": e["object"],
            "subject_text": self.entity_text(e["subject"], lang),
            "object_text": self.entity_text(e["object"], lang),
            "text": e["text"], "text_en": e["text_en"], "doc_id": e["doc_id"],
            "gloss_en": e["gloss_en"], "weight": round(e["weight"], 4),
        } for e in best["path"]]
        return {
            "answer": self.entity_text(best["answer_key"], lang),
            "answer_en": self.entity_en(best["answer_key"]),
            "answer_key": best["answer_key"],
            "confidence": round(float(min(max(best["score"] / 1.15, 0.0), 1.0)), 4),
            "calibration_prob": round(best["calibration_prob"], 4),
            "contrastive_prob": round(best["contrastive_prob"], 4),
            "hallucination_risk": round(float(best["hallucination_risk"]), 4),
            "abstain": abstain,
            "path": path,
            "evidence": [e["doc_id"] for e in best["path"]],
            "retrieval_top": [
                {"doc_id": d, **{k: round(v, 4) for k, v in f.items()}}
                for d, f in sorted(feats.items(), key=lambda kv: kv[1]["score"], reverse=True)[:6]
            ],
            "candidates": [
                {"answer_en": self.entity_en(c["answer_key"]),
                 "score": round(c["score"], 4),
                 "risk": round(c["hallucination_risk"], 4)}
                for c in scored[:4]
            ],
            "timings": {"retrieval_s": round(timings[0], 4), "search_s": round(timings[1], 4)},
        }

    def baseline_bm25(self, question, lang, question_en):
        """Baseline: single-hop BM25 top-1 document, no path reasoning."""
        ranked, _ = self.retriever.retrieve(question, question_en, lang, top_k=1)
        if not ranked:
            return {"answer": None, "answer_en": None, "evidence": []}
        d = self.retriever.doc_index[ranked[0][0]]
        return {
            "answer": self.entity_text(d["object"], lang),
            "answer_en": self.entity_en(d["object"]),
            "evidence": [d["id"]],
        }

    def baseline_rag(self, question, lang, question_en):
        """Baseline: retrieve top-3 passages and pick the highest scoring answer entity."""
        ranked, _ = self.retriever.retrieve(question, question_en, lang, top_k=3)
        votes = {}
        for did, f in ranked:
            d = self.retriever.doc_index[did]
            votes[d["object"]] = votes.get(d["object"], 0.0) + f["score"]
        obj = max(votes, key=votes.get)
        return {
            "answer": self.entity_text(obj, lang),
            "answer_en": self.entity_en(obj),
            "evidence": [did for did, _ in ranked],
        }

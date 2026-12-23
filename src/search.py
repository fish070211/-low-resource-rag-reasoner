"""A* and MCTS multi-hop path search over the evidence graph."""
import heapq
import math
import random
import re

import config

# Relation cues grouped by their position along the evidence chain from the anchor entity.
# Stage-0 cues attach directly to the anchor; stage-1/2 cues extend the chain afterwards.
QUESTION_CUE_PATTERNS = [
    (r"written by|authored by|wrote|author of", "write", 0),
    (r"founded by|founded|established by|founder of", "found", 0),
    (r"worked at|worked in|works at|\bworked\b", "work", 0),
    (r"born in|was born", "born", 0),
    (r"keeps|kept in|preserved in|holds", "kept", 1),
    (r"located|where is|which city|in which city", "located", 2),
]


def question_concept_sequence(question_en):
    """Return the expected ordered relation chain from the English pivot."""
    hits = []
    text = question_en.lower()
    for pattern, concept, stage in QUESTION_CUE_PATTERNS:
        m = re.search(pattern, text)
        if m:
            hits.append((stage, m.start(), concept))
    hits.sort()
    out = []
    for _, _, c in hits:
        if c not in out:
            out.append(c)
    return out


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def concept_alignment(query_seq, path_seq):
    """Order-aware alignment between the expected and actual relation chain."""
    if not query_seq:
        return 0.0
    lcs = _lcs(query_seq, path_seq)
    exact = 1.0 if path_seq[:len(query_seq)] == query_seq else 0.0
    return 0.6 * (lcs / len(query_seq)) + 0.4 * exact


def relation_concepts(edge):
    return {edge["gloss_en"]} if edge.get("gloss_en") else set()


def path_concept_coverage(path, query_concepts):
    """Fraction of query concept tokens supported by the path's relation chain."""
    if not query_concepts:
        return 0.0
    covered = set()
    for edge in path:
        covered |= relation_concepts(edge)
    return len(covered & query_concepts) / max(len(query_concepts), 1)


def path_quality(path, query_concepts, max_hops=config.MAX_HOPS, query_seq=None,
                 use_alignment=True):
    """Composite score of a candidate evidence path."""
    if not path:
        return -1.0
    mean_w = sum(e["weight"] for e in path) / len(path)
    min_w = min(e["weight"] for e in path)
    coverage = path_concept_coverage(path, query_concepts)
    align = (concept_alignment(query_seq or [], [e["gloss_en"] for e in path])
             if (use_alignment and query_seq) else 0.0)
    expected = max(len(query_seq), 2) if query_seq else 2
    hop_match = (1.0 if len(path) == expected else
                 max(0.0, 1.0 - 0.55 * abs(len(path) - expected))) if use_alignment else 1.0
    hop_penalty = 0.06 * abs(len(path) - 2) if len(path) <= max_hops else 1.0
    return (0.25 * mean_w + 0.12 * min_w + 0.15 * coverage
            + 1.15 * align + 0.70 * hop_match - hop_penalty)


def heuristic(node, remaining, query_concepts, entity_names=None):
    """Admissible-style heuristic: concept relevance of the current entity + hop prior."""
    rel = 0.0
    if entity_names and node in entity_names:
        name = entity_names[node].lower()
        rel = sum(0.15 for c in query_concepts if c in name and len(c) > 2)
    return min(rel, 0.45) + 0.08 * remaining


class AStarPathSearch:
    def __init__(self, graph, query_concepts, entity_names=None,
                 weight=config.ASTAR_WEIGHT, max_hops=config.MAX_HOPS,
                 top_k=24, query_seq=None, use_alignment=True):
        self.graph = graph
        self.query_concepts = query_concepts
        self.entity_names = entity_names or {}
        self.weight = weight
        self.max_hops = max_hops
        self.top_k = top_k
        self.query_seq = query_seq or []
        self.use_alignment = use_alignment

    def search(self, start):
        results = []
        heap = [(0.0, 0, start, [])]
        counter = 0
        while heap:
            f, _, node, path = heapq.heappop(heap)
            if len(path) > 0:
                q = path_quality(path, self.query_concepts, self.max_hops,
                                 self.query_seq, self.use_alignment)
                results.append((q, path))
            if len(path) >= self.max_hops:
                continue
            for edge in self.graph.successors(node):
                if edge["object"] in {e["subject"] for e in path} | {start}:
                    continue
                new_path = path + [edge]
                g = sum(e["weight"] for e in new_path)
                h = heuristic(edge["object"], self.max_hops - len(new_path),
                              self.query_concepts, self.entity_names)
                counter += 1
                heapq.heappush(heap, (-(g + self.weight * h), counter,
                                      edge["object"], new_path))
            if len(results) > 4000:
                break
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:self.top_k]


class MCTSPathSearch:
    """UCT-based search over alternative multi-hop evidence chains."""

    def __init__(self, graph, query_concepts, iterations=config.MCTS_ITERATIONS,
                 c=config.MCTS_C, max_hops=config.MAX_HOPS, seed=config.SEED,
                 query_seq=None, use_alignment=True):
        self.graph = graph
        self.query_concepts = query_concepts
        self.iterations = iterations
        self.c = c
        self.max_hops = max_hops
        self.rng = random.Random(seed)
        self.visited_counts = {}
        self.value_sums = {}
        self.best_paths = []
        self.query_seq = query_seq or []
        self.use_alignment = use_alignment

    def _simulate(self, start, path):
        node = start
        cur = list(path)
        while len(cur) < self.max_hops:
            edges = self.graph.successors(node)
            edges = [e for e in edges if e["object"] not in {x["subject"] for x in cur} | {start}]
            if not edges:
                break
            covered = {e["gloss_en"] for e in cur}
            ws = [max(e["weight"], 0.01) * (
                1.0 + 0.8 * (e["gloss_en"] in self.query_seq and e["gloss_en"] not in covered)
            ) for e in edges]
            edge = self.rng.choices(edges, weights=ws, k=1)[0]
            cur.append(edge)
            node = edge["object"]
        return cur

    def _uct(self, key, parent_visits):
        n = self.visited_counts.get(key, 0)
        if n == 0:
            return float("inf")
        q = self.value_sums.get(key, 0.0) / n
        return q + self.c * math.sqrt(math.log(max(parent_visits, 1)) / n)

    def search(self, start):
        self.best_paths = []
        for _ in range(self.iterations):
            path = []
            node = start
            while len(path) < self.max_hops:
                edges = self.graph.successors(node)
                edges = [e for e in edges if e["object"] not in {x["subject"] for x in path} | {start}]
                if not edges:
                    break
                parent_visits = sum(
                    self.visited_counts.get((start, tuple(x["doc_id"] for x in path[:i])), 0)
                    for i in range(len(path) + 1)
                )
                edge = max(edges, key=lambda e: self._uct(
                    (start, tuple(x["doc_id"] for x in path) + (e["doc_id"],)),
                    parent_visits,
                ))
                path.append(edge)
                key = (start, tuple(x["doc_id"] for x in path))
                self.visited_counts[key] = self.visited_counts.get(key, 0) + 1
                node = edge["object"]
            full = self._simulate(start, path) if len(path) < self.max_hops else path
            score = path_quality(full, self.query_concepts, self.max_hops,
                                 self.query_seq, self.use_alignment)
            key = (start, tuple(x["doc_id"] for x in path))
            self.value_sums[key] = self.value_sums.get(key, 0.0) + score
            if full:
                self.best_paths.append((score, full))
        self.best_paths.sort(key=lambda x: x[0], reverse=True)
        # de-duplicate by document chain
        seen, out = set(), []
        for score, p in self.best_paths:
            sig = tuple(e["doc_id"] for e in p)
            if sig not in seen:
                seen.add(sig)
                out.append((score, p))
            if len(out) >= 8:
                break
        return out

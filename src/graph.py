"""Evidence graph construction from retrieved candidate documents."""
from collections import defaultdict


class EvidenceGraph:
    """Directed entity-relation graph whose edges are backed by retrieved documents."""

    def __init__(self, doc_index, doc_features, max_docs=None):
        self.doc_index = doc_index
        self.doc_features = doc_features
        self.edges = []
        self.adj = defaultdict(list)
        self.nodes = set()
        docs = max_docs or list(doc_features.keys())
        # Normalise retrieval scores within the language so that BM25 magnitude
        # cannot overwhelm semantic path alignment.
        max_score = max((doc_features[d]["score"] for d in docs), default=1.0) or 1.0
        for did in docs:
            d = doc_index[did]
            base = doc_features[did]["score"] / max_score
            # Credibility prior: a document with glossary support is more trustworthy
            w = 0.75 * base + 0.25 * doc_features[did].get("gloss_overlap", 0.0)
            s, r, o = d["subject"], d["relation"], d["object"]
            edge = {
                "subject": s, "relation": r, "object": o,
                "doc_id": did, "weight": w, "text": d["text"],
                "text_en": d["text_en"], "is_distractor": d["is_distractor"],
                "gloss_en": d.get("gloss_en", ""),
            }
            self.edges.append(edge)
            self.adj[s].append(edge)
            self.nodes.add(s)
            self.nodes.add(o)

    def successors(self, node):
        return self.adj.get(node, [])

"""Multilingual hybrid retrieval: BM25 + character n-gram + cross-lingual glossary."""
import math
import re
from collections import Counter, defaultdict

import config

WORD_RE = re.compile(r"[\w\u0980-\u09FF\u0C00-\u0C7F]+", re.UNICODE)


def tokenize(text, lang=None, char_ngram=config.CHAR_NGRAM):
    """Word tokens plus character n-grams (essential for non-spaced scripts)."""
    words = [w.lower() for w in WORD_RE.findall(text)]
    grams = []
    for w in words:
        if len(w) >= char_ngram:
            grams.extend(w[i:i + char_ngram] for i in range(len(w) - char_ngram + 1))
        else:
            grams.append(w)
    return words, grams


class HybridRetriever:
    def __init__(self, documents, glossary, k1=config.BM25_K1, b=config.BM25_B,
                 char_ngram=config.CHAR_NGRAM, use_glossary=True):
        self.documents = documents
        self.glossary = glossary
        self.k1, self.b, self.n = k1, b, char_ngram
        self.use_glossary = use_glossary
        self.doc_index = {d["id"]: d for d in documents}
        self.term_freqs, self.char_freqs = {}, {}
        self.df, self.cdf = Counter(), Counter()
        self.doc_len, self.char_len = {}, {}
        self.avg_len, self.avg_char_len = 0.0, 0.0
        self.gloss_by_doc = {}
        self.avg_gloss_len = 0.0

        for d in documents:
            did = d["id"]
            words, grams = tokenize(d["text"], d["language"], char_ngram)
            self.term_freqs[did] = Counter(words)
            self.char_freqs[did] = Counter(grams)
            self.doc_len[did] = max(len(words), 1)
            self.char_len[did] = max(len(grams), 1)
            self.df.update(set(words))
            self.cdf.update(set(grams))
            concepts = set()
            for w in words:
                concepts.update(glossary.get(w, set()))
            if d.get("gloss_en"):
                concepts.add(d["gloss_en"])
            self.gloss_by_doc[did] = concepts

        n = max(len(documents), 1)
        self.avg_len = sum(self.doc_len.values()) / n
        self.avg_char_len = sum(self.char_len.values()) / n
        self.avg_gloss_len = max(sum(len(v) for v in self.gloss_by_doc.values()) / n, 1.0)
        self.N = n

    def _bm25(self, tf, df, dl, avgdl, terms):
        score = 0.0
        for t in terms:
            f = tf.get(t, 0)
            if not f:
                continue
            idf = math.log(1.0 + (self.N - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * (f * (self.k1 + 1)) / (
                f + self.k1 * (1 - self.b + self.b * dl / avgdl)
            )
        return score

    def features(self, question, question_en, candidate_ids, query_entity=None):
        q_words, q_grams = tokenize(question, char_ngram=self.n)
        en_words, en_grams = tokenize(question_en, char_ngram=self.n)
        q_concepts = set()
        for w in q_words:
            q_concepts.update(self.glossary.get(w, set()))
        q_concepts.update(en_words)

        feats = {}
        for did in candidate_ids:
            d = self.doc_index[did]
            bm = self._bm25(self.term_freqs[did], self.df, self.doc_len[did],
                            self.avg_len, q_words)
            cm = self._bm25(self.char_freqs[did], self.cdf, self.char_len[did],
                            self.avg_char_len, q_grams)
            en_bm = self._bm25(self.term_freqs[did], self.df, self.doc_len[did],
                               self.avg_len, en_words)
            en_cm = self._bm25(self.char_freqs[did], self.cdf, self.char_len[did],
                               self.avg_char_len, en_grams)
            gloss_overlap = 0.0
            if self.use_glossary and q_concepts:
                overlap = len(q_concepts & self.gloss_by_doc[did])
                gloss_overlap = overlap / max(len(q_concepts), 1)
            entity_hit = 1.0 if (
                query_entity and
                (d["subject"] == query_entity or d["object"] == query_entity)
            ) else 0.0
            # A document written in the target language is preferred over other languages
            feats[did] = {
                "bm25": bm,
                "char_bm25": cm,
                "en_bm25": en_bm,
                "en_char_bm25": en_cm,
                "gloss_overlap": gloss_overlap,
                "entity_hit": entity_hit,
                "score": (0.45 * bm + 0.25 * cm + 0.12 * en_cm
                          + (0.55 * gloss_overlap if self.use_glossary else 0.0)
                          + 0.35 * entity_hit),
            }
        return feats

    def retrieve(self, question, question_en, lang, top_k=config.TOP_K_RETRIEVE,
                 query_entity=None, candidate_pool=None):
        pool = candidate_pool if candidate_pool is not None else [
            d["id"] for d in self.documents if d["language"] == lang
        ]
        feats = self.features(question, question_en, pool, query_entity)
        ranked = sorted(feats.items(), key=lambda kv: kv[1]["score"], reverse=True)
        return ranked[:top_k], feats

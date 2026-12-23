"""Dataset loading, glossary access and calibration/evaluation split."""
import json
from collections import defaultdict
from pathlib import Path

import config


class Benchmark:
    def __init__(self, path=None, glossary_path=None):
        path = Path(path) if path else config.BENCHMARK_PATH
        glossary_path = Path(glossary_path) if glossary_path else config.GLOSSARY_PATH
        self.raw = json.loads(path.read_text(encoding="utf-8"))
        self.glossary = {
            k: set(v)
            for k, v in json.loads(glossary_path.read_text(encoding="utf-8")).items()
        }
        self.documents = self.raw["documents"]
        self.questions = self.raw["questions"]
        self.docs_by_id = {d["id"]: d for d in self.documents}
        self.docs_by_lang = defaultdict(list)
        for d in self.documents:
            self.docs_by_lang[d["language"]].append(d)

    def split(self, per_lang_calibration=config.CALIBRATION_PER_LANG):
        """Deterministic split: first N questions per language for calibration."""
        calib, test = [], []
        for lang in self.raw["languages"]:
            qs = [q for q in self.questions if q["language"] == lang]
            calib.extend(qs[:per_lang_calibration])
            test.extend(qs[per_lang_calibration:])
        return calib, test

    def concept_tokens(self, text):
        """Map surface tokens to English concept tokens via the glossary."""
        concepts = set()
        for word in text.lower().split():
            cleaned = word.strip(".,।ు!?()[]:;\"'")
            if cleaned in self.glossary:
                concepts.update(self.glossary[cleaned])
        return concepts

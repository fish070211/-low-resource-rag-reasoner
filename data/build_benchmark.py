"""Build a reproducible TyDiQA/MLQA-style low-resource multi-hop benchmark.

Each question is derived from a verified 2-hop or 3-hop path over a
language-specific evidence graph, with hard distractor documents that reuse the
same entities but state a conflicting relation (hallucination traps).

Run: python data/build_benchmark.py
"""
import json
import random
from pathlib import Path

SEED = 2026
OUT_DIR = Path(__file__).resolve().parent
PERSONS = ["amina", "juma", "neema", "baraka", "zawadi", "haki", "sana", "tatu"]
CITY_IDS = [f"c{i}" for i in range(8)]
ORG_IDS = [f"o{i}" for i in range(8)]
WORK_IDS = [f"w{i}" for i in range(4)]

LANGUAGES = {
    "sw": {
        "name": "Swahili",
        "entities": {
            "amina": "Amina", "juma": "Juma", "neema": "Neema", "baraka": "Baraka",
            "zawadi": "Zawadi", "haki": "Haki", "sana": "Sana", "tatu": "Tatu",
            "o0": "Chuo Kikuu cha Dar es Salaam", "o1": "Chuo Kikuu cha Nairobi",
            "o2": "Makumbusho ya Kitaifa", "o3": "Shirika la Amani",
            "o4": "Chuo Kikuu cha Kampala", "o5": "Chuo cha Ufundi",
            "o6": "Jumuiya ya Wafanyabiashara", "o7": "Kituo cha Utamaduni",
            "c0": "Dar es Salaam", "c1": "Nairobi", "c2": "Kampala", "c3": "Mombasa",
            "c4": "Kigali", "c5": "Arusha", "c6": "Zanzibar", "c7": "Dodoma",
            "w0": "Kitabu cha Bahari", "w1": "Wimbo wa Amani",
            "w2": "Hadithi za Mlima", "w3": "Barua za Jioni",
        },
        "relations": {
            "born_in": "{s} alizaliwa huko {o}.",
            "worked_at": "{s} alifanya kazi katika {o}.",
            "founded": "{s} alianzisha {o}.",
            "located_in": "{s} iko huko {o}.",
            "author_of": "{s} aliandika {o}.",
            "kept_at": "{s} imehifadhiwa katika {o}.",
        },
        "rel_gloss": {
            "born_in": "born", "worked_at": "work", "founded": "found",
            "located_in": "located", "author_of": "write", "kept_at": "kept",
        },
        "templates": {
            ("worked_at", "located_in"): (
                "Where is the institution where {x} worked located?",
                "Taasisi ambayo {x} alifanya kazi iko wapi?",
            ),
            ("founded", "located_in"): (
                "In which city is the institution founded by {x} located?",
                "Taasisi aliyoianzisha {x} iko katika jiji gani?",
            ),
            ("author_of", "kept_at", "located_in"): (
                "In which city is the institution that keeps the work written by {x} located?",
                "Taasisi inayohifadhi kitabu kilichoandikwa na {x} iko katika jiji gani?",
            ),
            ("author_of", "kept_at"): (
                "Which institution keeps the work written by {x}?",
                "Taasisi gani inahifadhi kitabu kilichoandikwa na {x}?",
            ),
        },
    },
    "bn": {
        "name": "Bengali",
        "entities": {
            "amina": "আমিনা", "juma": "জুমা", "neema": "নীমা", "baraka": "বারাকা",
            "zawadi": "জওয়াদি", "haki": "হাকি", "sana": "সানা", "tatu": "তাতু",
            "o0": "ঢাকা বিশ্ববিদ্যালয়", "o1": "চট্টগ্রাম বিশ্ববিদ্যালয়",
            "o2": "বাংলা একাডেমি", "o3": "শান্তি সংস্থা",
            "o4": "সিলেট বিশ্ববিদ্যালয়", "o5": "রাজশাহী বিশ্ববিদ্যালয়",
            "o6": "জাতীয় জাদুঘর", "o7": "কলা ভবন",
            "c0": "ঢাকা", "c1": "চট্টগ্রাম", "c2": "সিলেট", "c3": "রাজশাহী",
            "c4": "খুলনা", "c5": "বরিশাল", "c6": "রংপুর", "c7": "ময়মনসিংহ",
            "w0": "সমুদ্রের গল্প", "w1": "আলোর গান",
            "w2": "পাহাড়ের কথা", "w3": "সন্ধ্যার চিঠি",
        },
        "relations": {
            "born_in": "{s} {o}-এ জন্মগ্রহণ করেন।",
            "worked_at": "{s} {o}-এ কাজ করেছেন।",
            "founded": "{s} {o} প্রতিষ্ঠা করেন।",
            "located_in": "{s} {o}-এ অবস্থিত।",
            "author_of": "{s} {o} রচনা করেন।",
            "kept_at": "{s} {o}-এ সংরক্ষিত আছে।",
        },
        "rel_gloss": {
            "born_in": "born", "worked_at": "work", "founded": "found",
            "located_in": "located", "author_of": "write", "kept_at": "kept",
        },
        "templates": {
            ("worked_at", "located_in"): (
                "Where is the institution where {x} worked located?",
                "{x} যে প্রতিষ্ঠানে কাজ করেছেন তা কোথায় অবস্থিত?",
            ),
            ("founded", "located_in"): (
                "In which city is the institution founded by {x} located?",
                "{x} প্রতিষ্ঠিত প্রতিষ্ঠানটি কোন শহরে অবস্থিত?",
            ),
            ("author_of", "kept_at", "located_in"): (
                "In which city is the institution that keeps the work written by {x} located?",
                "{x} রচিত গ্রন্থটি যে প্রতিষ্ঠানে সংরক্ষিত আছে তা কোন শহরে অবস্থিত?",
            ),
            ("author_of", "kept_at"): (
                "Which institution keeps the work written by {x}?",
                "{x} রচিত গ্রন্থটি কোন প্রতিষ্ঠানে সংরক্ষিত আছে?",
            ),
        },
    },
    "te": {
        "name": "Telugu",
        "entities": {
            "amina": "అమీనా", "juma": "జుమా", "neema": "నీమా", "baraka": "బరాకా",
            "zawadi": "జవాదీ", "haki": "హాకీ", "sana": "సానా", "tatu": "తాతు",
            "o0": "హైదరాబాద్ విశ్వవిద్యాలయం", "o1": "ఆంధ్ర విశ్వవిద్యాలయం",
            "o2": "తెలుగు అకాడమీ", "o3": "శాంతి సంస్థ",
            "o4": "ఉస్మానియా కళాశాల", "o5": "శ్రీ వెంకటేశ్వర విశ్వవిద్యాలయం",
            "o6": "జాతీయ మ్యూజియం", "o7": "కళా భవనం",
            "c0": "హైదరాబాద్", "c1": "చెన్నై", "c2": "విశాఖపట్నం", "c3": "తిరుపతి",
            "c4": "విజయవాడ", "c5": "గుంటూరు", "c6": "వరంగల్", "c7": "కాకినాడ",
            "w0": "సముద్ర కథ", "w1": "వెలుగు పాట",
            "w2": "కొండల కథ", "w3": "సాయంత్రం ఉత్తరం",
        },
        "relations": {
            "born_in": "{s} {o} లో జన్మించారు.",
            "worked_at": "{s} {o} లో పనిచేశారు.",
            "founded": "{s} {o} ని స్థాపించారు.",
            "located_in": "{s} {o} లో ఉంది.",
            "author_of": "{s} {o} ని రచించారు.",
            "kept_at": "{s} {o} లో భద్రపరచబడింది.",
        },
        "rel_gloss": {
            "born_in": "born", "worked_at": "work", "founded": "found",
            "located_in": "located", "author_of": "write", "kept_at": "kept",
        },
        "templates": {
            ("worked_at", "located_in"): (
                "Where is the institution where {x} worked located?",
                "{x} పనిచేసిన సంస్థ ఎక్కడ ఉంది?",
            ),
            ("founded", "located_in"): (
                "In which city is the institution founded by {x} located?",
                "{x} స్థాపించిన సంస్థ ఏ నగరంలో ఉంది?",
            ),
            ("author_of", "kept_at", "located_in"): (
                "In which city is the institution that keeps the work written by {x} located?",
                "{x} రచించిన గ్రంథాన్ని భద్రపరిచే సంస్థ ఏ నగరంలో ఉంది?",
            ),
            ("author_of", "kept_at"): (
                "Which institution keeps the work written by {x}?",
                "{x} రచించిన గ్రంథాన్ని ఏ సంస్థ భద్రపరుస్తుంది?",
            ),
        },
    },
}

EN_NAMES = {
    "amina": "Amina", "juma": "Juma", "neema": "Neema", "baraka": "Baraka",
    "zawadi": "Zawadi", "haki": "Haki", "sana": "Sana", "tatu": "Tatu",
    "o0": "University of Dar es Salaam", "o1": "University of Nairobi",
    "o2": "National Museum", "o3": "Peace Organization",
    "o4": "University of Kampala", "o5": "Technical College",
    "o6": "Business Association", "o7": "Cultural Center",
    "c0": "Dar es Salaam", "c1": "Nairobi", "c2": "Kampala", "c3": "Mombasa",
    "c4": "Kigali", "c5": "Arusha", "c6": "Zanzibar", "c7": "Dodoma",
    "w0": "Book of the Sea", "w1": "Song of Peace",
    "w2": "Tales of the Mountain", "w3": "Evening Letters",
}


def make_triples():
    """Construct a consistent evidence graph shared across languages."""
    triples = []
    for i, p in enumerate(PERSONS):
        triples.append((p, "born_in", CITY_IDS[i]))
        triples.append((p, "worked_at", ORG_IDS[i]))
        triples.append((p, "founded", ORG_IDS[(i + 3) % 8]))
        w = WORK_IDS[i % 4]
        triples.append((p, "author_of", w))
    for i, o in enumerate(ORG_IDS):
        triples.append((o, "located_in", CITY_IDS[i]))
    for i, w in enumerate(WORK_IDS):
        triples.append((w, "kept_at", ORG_IDS[(i + 1) % 8]))
    return triples


def find_paths(triples, start, hops):
    adj = {}
    for s, r, o in triples:
        adj.setdefault(s, []).append((r, o))
    paths = []

    def dfs(node, depth, chain, seen):
        if depth == hops:
            paths.append(list(chain))
            return
        for r, nxt in adj.get(node, []):
            if nxt in seen:
                continue
            dfs(nxt, depth + 1, chain + [(node, r, nxt)], seen | {nxt})

    dfs(start, 0, [], {start})
    return paths


def build():
    rng = random.Random(SEED)
    triples = make_triples()
    documents, questions, glossary = [], [], {}

    for code, cfg in LANGUAGES.items():
        ents = cfg["entities"]
        for rel, gloss in cfg["rel_gloss"].items():
            cleaned = cfg["relations"][rel].replace("{s}", " ").replace("{o}", " ")
            for word in cleaned.split():
                token = word.strip(".,।ు").lower()
                if token:
                    glossary.setdefault(token, set()).add(gloss)
        for key in ents:
            glossary.setdefault(ents[key].lower(), set()).add(EN_NAMES[key].lower())

        triple_to_doc = {}
        for idx, tr in enumerate(triples):
            s, r, o = tr
            doc_id = f"{code}_d{idx:02d}"
            documents.append({
                "id": doc_id, "language": code,
                "text": cfg["relations"][r].format(s=ents[s], o=ents[o]),
                "text_en": f"{EN_NAMES[s]} {r.replace('_', ' ')} {EN_NAMES[o]}.",
                "subject": s, "relation": r, "object": o,
                "gloss_en": cfg["rel_gloss"][r],
                "is_distractor": False,
            })
            triple_to_doc[tr] = doc_id

        rel_names = list(cfg["relations"])
        for idx, (s, r, o) in enumerate(triples):
            for j, wrong_r in enumerate(rng.sample([x for x in rel_names if x != r], 2)):
                documents.append({
                    "id": f"{code}_x{idx:02d}_{j}", "language": code,
                    "text": cfg["relations"][wrong_r].format(s=ents[s], o=ents[o]),
                    "text_en": f"{EN_NAMES[s]} {wrong_r.replace('_', ' ')} {EN_NAMES[o]}.",
                    "subject": s, "relation": wrong_r, "object": o,
                    "gloss_en": cfg["rel_gloss"][wrong_r],
                    "is_distractor": True,
                })

        q_count = 0
        for start in PERSONS:
            for hops in (2, 3):
                for path in find_paths(triples, start, hops):
                    rels = tuple(p[1] for p in path)
                    if rels not in cfg["templates"]:
                        continue
                    q_en_tpl, q_local_tpl = cfg["templates"][rels]
                    q_count += 1
                    answer_key = path[-1][2]
                    questions.append({
                        "id": f"{code}_q{q_count:02d}",
                        "language": code,
                        "language_name": cfg["name"],
                        "question": q_local_tpl.format(x=ents[start]),
                        "question_en": q_en_tpl.format(x=EN_NAMES[start]),
                        "answer": ents[answer_key],
                        "answer_en": EN_NAMES[answer_key],
                        "answer_key": answer_key,
                        "query_entity": start,
                        "hops": hops,
                        "supporting_docs": [triple_to_doc[p] for p in path],
                        "supporting_triples": [
                            {"subject": s, "relation": r, "object": o} for s, r, o in path
                        ],
                    })

    benchmark = {
        "name": "LR-MultiHop-Bench v1",
        "seed": SEED,
        "description": "Reproducible TyDiQA/MLQA-style low-resource multilingual multi-hop QA benchmark with hard relation-conflict distractors.",
        "languages": list(LANGUAGES.keys()),
        "documents": documents,
        "questions": questions,
    }
    (OUT_DIR / "low_resource_benchmark.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "cross_lingual_glossary.json").write_text(
        json.dumps({k: sorted(v) for k, v in glossary.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "entity_names.json").write_text(
        json.dumps({"local": {c: LANGUAGES[c]["entities"] for c in LANGUAGES},
                    "en": EN_NAMES}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(documents)} documents and {len(questions)} questions for {len(LANGUAGES)} languages.")


if __name__ == "__main__":
    build()

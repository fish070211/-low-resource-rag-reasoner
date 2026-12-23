"""Global configuration for the low-resource retrieval-augmented reasoning system."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "experiments" / "results"
APP_DIR = ROOT / "app"

BENCHMARK_PATH = DATA_DIR / "low_resource_benchmark.json"
GLOSSARY_PATH = DATA_DIR / "cross_lingual_glossary.json"

# Retrieval
BM25_K1 = 1.5
BM25_B = 0.75
CHAR_NGRAM = 3
TOP_K_RETRIEVE = 12

# Path search
MAX_HOPS = 3
ASTAR_WEIGHT = 0.6          # weight of heuristic in f = g + w*h
MCTS_ITERATIONS = 120
MCTS_C = 1.4

# Calibration & contrastive re-ranking
CALIBRATION_PER_LANG = 6
CONTRASTIVE_EPOCHS = 120
CONTRASTIVE_LR = 0.05
CONTRASTIVE_MARGIN = 0.35

# Random seed for reproducibility
SEED = 2026

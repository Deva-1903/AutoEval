from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
PACKAGE_DIR = Path(__file__).parent
DATA_DIR = PACKAGE_DIR / "data"
OUT_DIR = ROOT_DIR / "out"
REPORTS_DIR = ROOT_DIR / "reports"

CORPUS_PATH = DATA_DIR / "corpus.jsonl"
SEED_EVAL_PATH = DATA_DIR / "seed_eval.jsonl"
HOLDOUT_EVAL_PATH = DATA_DIR / "holdout_eval.jsonl"
LEADERBOARD_PATH = ROOT_DIR / "leaderboard.md"
PROMPT_PATH = ROOT_DIR / "prompt.md"

DEFAULT_SEED = 2026
DEFAULT_K = 10

GOOD_SYSTEMS = ["hybrid"]
BAD_SYSTEMS = ["random", "keyword"]
MID_SYSTEMS = ["tfidf", "bm25"]

DP_EDITABLE_WEIGHT = 0.2
DP_HOLDOUT_WEIGHT = 0.8

COST_COEF = 0.05
REDUNDANCY_COEF = 0.20
FLAKINESS_COEF = 0.50

MIN_DELTA = 0.005
DEFAULT_AGENT_BRANCH = "agent/autoeval"
TARGET_EDITABLE_SIZE = 120
CANDIDATES_PER_ITER = 16
BATCH_ADD = 3
MAX_REMOVE = 3

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "its",
    "not",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
    "which",
    "who",
    "what",
    "where",
    "when",
    "about",
    "find",
    "need",
    "want",
}

# Query-side expansions used by the hybrid retriever and generators.
SYNONYMS = {
    "cinema": ["film", "motionpicture", "movie"],
    "music": ["melody", "songcraft", "audio"],
    "books": ["literature", "novel", "volume"],
    "philosophy": ["ethics", "metaphysics", "thought"],
    "cooking": ["cookery", "culinary", "kitchen"],
    "systems": ["infrastructure", "platform", "architecture"],
    "ml": ["machinelearning", "predictive", "modeling"],
    "history": ["chronicle", "past", "archive"],
    "geography": ["maps", "terrain", "region"],
    "sports": ["athletics", "competition", "gameplay"],
    "finance": ["markets", "investing", "capital"],
}

TOPICS = [
    "music",
    "books",
    "cinema",
    "philosophy",
    "cooking",
    "systems",
    "ml",
    "history",
    "geography",
    "sports",
    "finance",
]

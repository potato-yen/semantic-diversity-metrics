"""Numerical tolerances and settings for the proposal's Pilot."""

EIGENVALUE_ATOL = 1e-10
GRAM_ATOL = 1e-10
PAIR_ATOL = 1e-10
PAIR_RTOL = 1e-8

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIM = 384
BATCH_SIZE = 64
CPU_THREADS = 4
MIN_PER_INTENT = 30
SUBSET_SIZE = 300
PILOT_REPEATS = 3
PILOT_SEED_START = 1000
# Reserved for the formal experiment after review.
FORMAL_SEED_START = 2000

# (total domains, intents per domain, utterances per intent)
A = ((10, 1, 30), (10, 3, 10), (10, 5, 6), (10, 10, 3), (10, 15, 2))
B = ((1, 10, 30), (2, 5, 30), (5, 2, 30), (10, 1, 30))
C_BASE = (10, 1, 30)
C_COPIES_PER_INTENT = (0, 3, 9, 15)

"""Training defaults shared by the runner, sampler and validation controller."""

OPTIONS = dict(
    batch=32,
    micro=8,
    padded_limit=512,
    check_every=500,
    validation_words=200,
    validation_sentences=30,
    seed=137,
)

INITIAL_SEED = 42
CONTINUATION_SEED = 138
WINDOW_SEED_STRIDE = 10_000
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
WARMUP_STEPS = 256
WARMUP_TOKENS = 1024
SENTENCE_PROBABILITY = 0.25
INITIAL_LR = 1e-4
CONTINUATION_LR = 5e-5
MIN_LR = 1e-6
LR_FACTOR = 0.5
LR_PATIENCE = 2
LOSS_STAGE_PATIENCE = 5
ACCURACY_STAGE_PATIENCE = 10
ADAPTIVE_EPOCHS = 10
EXPANSION_EPOCHS = 1
ADAPTIVE_VALIDATION_WORDS = 500

# Accuracy and error deltas are in percentage points. Loss is in model units.
ACCURACY_EPSILON = 1e-8
LOSS_DELTA = 1e-4
CER_DELTA = 0.01
MAX_ACCURACY_DROP = 5
MAX_SENTENCE_REGRESSION = 2
JOINT_GAP = 3
REQUIRED_SIGNALS = 2
MODERATE_GAP = 7
LARGE_GAP = 15
RECOVERY_SHARES = (0.9, 0.1, 0.5)

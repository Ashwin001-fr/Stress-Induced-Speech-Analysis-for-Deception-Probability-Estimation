"""Central configuration file for Stress-Induced Speech Analysis project."""

from pathlib import Path

# =============================================================================
# DIRECTORY PATHS
# =============================================================================
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
TRUTHFUL_DIR = DATA_DIR / "truthful"
DECEPTIVE_DIR = DATA_DIR / "deceptive"
METADATA_CSV = DATA_DIR / "metadata.csv"
FEATURES_CSV = DATA_DIR / "features.csv"
LSTM_SEQUENCES_NPY = DATA_DIR / "lstm_sequences.npy"
LSTM_LABELS_NPY = DATA_DIR / "lstm_labels.npy"
MODELS_DIR = ROOT_DIR / "models" / "saved"
REPORTS_DIR = ROOT_DIR / "reports"
VISUALIZATIONS_DIR = ROOT_DIR / "visualizations"

# =============================================================================
# AUDIO PARAMETERS
# =============================================================================
SAMPLE_RATE = 22050
N_MFCC = 13
N_MELS = 128
HOP_LENGTH = 512
FRAME_LENGTH = 2048
AUDIO_DURATION = 3          # seconds
MAX_LSTM_FRAMES = 130       # Fixed sequence length for LSTM input
N_HARMONICS = 10            # Number of harmonics in synthetic signal

# =============================================================================
# DATASET PARAMETERS
# =============================================================================
NUM_SAMPLES = 500
NUM_TRUTHFUL = 250
NUM_DECEPTIVE = 250
RANDOM_SEED = 42

# =============================================================================
# TRUTHFUL SIGNAL PARAMETERS
# =============================================================================
TRUTHFUL_F0_RANGE = (100, 220)          # Hz - moderate overlap with deceptive
TRUTHFUL_F0_STD_RANGE = (2, 18)         # Slightly elevated, some overlap
TRUTHFUL_SHIMMER_RANGE = (0.01, 0.05)   # 1% - 5%
TRUTHFUL_HNR_RANGE = (10, 30)           # dB - extends into deceptive HNR range
TRUTHFUL_NOISE_RANGE = (0.005, 0.032)   # Moderate noise, partial overlap

# =============================================================================
# DECEPTIVE SIGNAL PARAMETERS
# =============================================================================
DECEPTIVE_F0_RANGE = (150, 280)         # Hz - overlaps truthful upper range
DECEPTIVE_F0_STD_RANGE = (8, 40)        # Overlaps truthful upper F0_std
DECEPTIVE_SHIMMER_RANGE = (0.03, 0.09)  # 3% - 9% (overlaps truthful upper)
DECEPTIVE_HNR_RANGE = (5, 18)           # dB - overlaps truthful lower HNR
DECEPTIVE_NOISE_RANGE = (0.020, 0.08)   # Overlaps truthful upper noise
DECEPTIVE_PAUSE_PROBABILITY = 0.12      # Probability of silence per frame

# Fraction of labels to flip to simulate annotation uncertainty (~3% noise)
LABEL_NOISE_RATE = 0.03

# =============================================================================
# TRAINING PARAMETERS
# =============================================================================
TEST_SIZE = 0.2
VAL_SIZE = 0.1
N_FOLDS = 3
BATCH_SIZE = 32
EPOCHS = 20
LSTM_LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5

# =============================================================================
# MODEL HYPERPARAMETERS
# =============================================================================
SVM_PARAM_GRID = {
    "C": [1, 10, 100],
    "gamma": ["scale", "auto"],
    "kernel": ["rbf"],
}
SVM_CV_FOLDS = 3

RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_SPLIT = 2

XGB_N_ESTIMATORS = 100
XGB_LEARNING_RATE = 0.1
XGB_MAX_DEPTH = 6
XGB_SUBSAMPLE = 0.8

GB_N_ESTIMATORS = 100
GB_LEARNING_RATE = 0.1
GB_MAX_DEPTH = 3

LR_C = 1.0
LR_MAX_ITER = 1000

KNN_N_NEIGHBORS = 5

# =============================================================================
# STRESS SCORE WEIGHTS
# =============================================================================
STRESS_SCORE_WEIGHTS = {
    "f0_std_norm": 0.30,
    "jitter_norm": 0.25,
    "shimmer_norm": 0.25,
    "hnr_inv_norm": 0.20,
}

# =============================================================================
# DECEPTION PROBABILITY THRESHOLDS
# =============================================================================
TRUTHFUL_THRESHOLD = 0.3
UNCERTAIN_THRESHOLD = 0.6

# =============================================================================
# VISUALIZATION PARAMETERS
# =============================================================================
FIGURE_DPI = 150
FIGURE_SIZE_STANDARD = (10, 6)
FIGURE_SIZE_LARGE = (15, 10)
COLORMAP_TRUTHFUL = "#2196F3"   # Blue
COLORMAP_DECEPTIVE = "#F44336"  # Red

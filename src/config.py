import os

# Audio & Signal Processing Parameters
SAMPLE_RATE = 22050
DURATION = 3.5  # seconds
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)  # 77,175 samples
TOP_DB = 30  # Silence trimming threshold in dB

# Spectral & Prosodic Feature Parameters
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 40
# Number of time frames for 77,175 samples at hop_length=512: floor(77175 / 512) + 1 = 151
EXPECTED_FRAMES = (TARGET_SAMPLES // HOP_LENGTH) + 1

# RAVDESS Emotion Labels (01 to 08 -> 0 to 7)
EMOTION_MAP = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}
CLASS_NAMES = [EMOTION_MAP[f"{i:02d}"] for i in range(1, 9)]
NUM_CLASSES = len(CLASS_NAMES)

# High-distress emotion indices for Call Center Triage (Angry=4, Fearful=5)
DISTRESS_INDICES = [4, 5]

# Training & Splitting Hyperparameters
RANDOM_SEED = 42
BATCH_SIZE = 32
EPOCHS = 60
INITIAL_LR = 1e-3
WEIGHT_DECAY = 1e-4

# Paths
DATA_DIR = os.environ.get("RAVDESS_DATA_DIR", "data/ravdess")
ARTIFACTS_DIR = "artifacts"
RESULTS_DIR = "results"

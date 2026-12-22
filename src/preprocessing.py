import os
import glob
import numpy as np
import pandas as pd
import librosa
from src.config import (
    SAMPLE_RATE,
    TARGET_SAMPLES,
    TOP_DB,
    N_FFT,
    HOP_LENGTH,
    N_MELS,
    N_MFCC,
    EXPECTED_FRAMES,
    EMOTION_MAP,
)


def parse_ravdess_metadata(data_dir: str) -> pd.DataFrame:
    '''
    Scans the RAVDESS directory recursively for .wav speech files and parses
    the 7-part filename identifier (Modality-Channel-Emotion-Intensity-Statement-Repetition-Actor).
    '''
    wav_files = glob.glob(os.path.join(data_dir, "**", "*.wav"), recursive=True)
    records = []
    for path in sorted(wav_files):
        fname = os.path.basename(path)
        parts = os.path.splitext(fname)[0].split("-")
        if len(parts) != 7:
            continue
        modality, channel, emotion_code, intensity, statement, repetition, actor_str = parts
        # Filter strictly for speech recordings (vocal channel == '01')
        if channel != "01" or emotion_code not in EMOTION_MAP:
            continue
        actor_id = int(actor_str)
        records.append({
            "filepath": path,
            "filename": fname,
            "emotion_code": emotion_code,
            "emotion": EMOTION_MAP[emotion_code],
            "label": int(emotion_code) - 1,
            "intensity": "Strong" if intensity == "02" else "Normal",
            "statement": int(statement),
            "actor_id": actor_id,
            "gender": "Female" if actor_id % 2 == 0 else "Male",
        })
    df = pd.DataFrame(records)
    if df.empty:
        raise FileNotFoundError(
            f"No valid RAVDESS speech .wav files found in '{data_dir}'. "
            "Ensure Actor_01..Actor_24 folders are placed inside data/ravdess/."
        )
    return df


def load_and_standardize_audio(filepath: str) -> np.ndarray:
    '''Loads WAV at 22,050 Hz mono, trims leading/trailing silence, and pads/crops to 3.5s.'''
    y, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
    y_trimmed, _ = librosa.effects.trim(y, top_db=TOP_DB)
    if len(y_trimmed) == 0:
        y_trimmed = y
    return fix_audio_length(y_trimmed)


def fix_audio_length(y: np.ndarray) -> np.ndarray:
    '''Center-crops or zero-pads waveform to TARGET_SAMPLES.'''
    if len(y) > TARGET_SAMPLES:
        start = (len(y) - TARGET_SAMPLES) // 2
        return y[start : start + TARGET_SAMPLES]
    elif len(y) < TARGET_SAMPLES:
        pad_total = TARGET_SAMPLES - len(y)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(y, (pad_left, pad_right), mode="constant")
    return y


def augment_waveform(y: np.ndarray, rng: np.random.Generator) -> list:
    '''
    Generates 3 label-preserving augmentations strictly for training data:
    1. Additive Gaussian Noise (~20 dB SNR)
    2. Pitch Shift (+/- 2 semitones)
    3. Time Stretch (0.9x or 1.1x speed)
    '''
    augmented = []

    # 1. Additive Gaussian Noise
    rms = np.sqrt(np.mean(y ** 2)) + 1e-8
    noise_std = rms / (10 ** (20.0 / 20.0))
    y_noise = y + rng.normal(0.0, noise_std, size=y.shape).astype(np.float32)
    augmented.append(fix_audio_length(y_noise))

    # 2. Pitch Shift
    steps = float(rng.choice([-2.0, -1.5, 1.5, 2.0]))
    y_pitch = librosa.effects.pitch_shift(y=y, sr=SAMPLE_RATE, n_steps=steps)
    augmented.append(fix_audio_length(y_pitch))

    # 3. Time Stretch
    rate = float(rng.choice([0.9, 1.1]))
    y_stretch = librosa.effects.time_stretch(y=y, rate=rate)
    augmented.append(fix_audio_length(y_stretch))

    return augmented


def _align_frames(feat_2d: np.ndarray, target_frames: int = EXPECTED_FRAMES) -> np.ndarray:
    '''Ensures time axis (axis=1) matches target_frames exactly.'''
    t = feat_2d.shape[1]
    if t > target_frames:
        return feat_2d[:, :target_frames]
    elif t < target_frames:
        return np.pad(feat_2d, ((0, 0), (0, target_frames - t)), mode="edge")
    return feat_2d


def extract_features_from_waveform(y: np.ndarray) -> dict:
    '''
    Extracts three feature representations from a standardized 3.5s waveform:
    - log_mel: (128, EXPECTED_FRAMES, 1) 2D Log-Mel Spectrogram
    - seq_features: (EXPECTED_FRAMES, 44) frame-level 40 MFCCs + 4 prosodic contours
    - svm_vector: (88,) mean + std summary of 44 acoustic features for RBF-SVM baseline
    '''
    # 1. Log-Mel Spectrogram (128 x T)
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    log_mel = _align_frames(log_mel, EXPECTED_FRAMES)
    log_mel_3d = np.expand_dims(log_mel.astype(np.float32), axis=-1)

    # 2. Frame-level MFCCs (40 x T)
    mfcc = librosa.feature.mfcc(
        y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mfcc = _align_frames(mfcc, EXPECTED_FRAMES)

    # 3. Prosodic & Spectral Contours (4 x T): F0 pitch, RMS energy, Spectral Roll-off, ZCR
    f0 = librosa.yin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
        sr=SAMPLE_RATE, frame_length=N_FFT, hop_length=HOP_LENGTH
    )
    f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)[np.newaxis, :]
    f0 = _align_frames(f0, EXPECTED_FRAMES)

    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)
    rms = _align_frames(rms, EXPECTED_FRAMES)

    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    rolloff = _align_frames(rolloff, EXPECTED_FRAMES)

    zcr = librosa.feature.zero_crossing_rate(
        y=y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )
    zcr = _align_frames(zcr, EXPECTED_FRAMES)

    # Combine into (44, T) -> transpose to (T, 44) for BiGRU
    combined_seq = np.vstack([mfcc, f0, rms, rolloff, zcr]).astype(np.float32)
    seq_features = combined_seq.T  # (EXPECTED_FRAMES, 44)

    # Aggregated 88-D vector (mean + std across frames) for classical RBF-SVM baseline
    feat_mean = np.mean(combined_seq, axis=1)
    feat_std = np.std(combined_seq, axis=1)
    svm_vector = np.concatenate([feat_mean, feat_std]).astype(np.float32)

    return {
        "log_mel": log_mel_3d,
        "seq_features": seq_features,
        "svm_vector": svm_vector,
    }

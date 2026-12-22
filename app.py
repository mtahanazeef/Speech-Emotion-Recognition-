import os
import sys
import joblib
import numpy as np
import tensorflow as tf
import gradio as gr

from src.config import ARTIFACTS_DIR, CLASS_NAMES, EXPECTED_FRAMES
from src.preprocessing import load_and_standardize_audio, extract_features_from_waveform

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "dual_stream_ser.keras")
SCALER_PATH = os.path.join(ARTIFACTS_DIR, "feature_scalers.joblib")


def load_inference_assets():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            "Trained artifacts not found. Run `python -m src.train_and_evaluate` first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    scalers = joblib.load(SCALER_PATH)
    return model, scalers


def compute_triage_urgency(probs: np.ndarray) -> tuple[float, str]:
    '''
    Computes domain-specific Call Center Urgency Index:
    Weights Angry (idx 4) + Fearful (idx 5) + 0.5 * Sad (idx 3), capped at 100%.
    '''
    urgency_score = min(1.0, float(probs[4] + probs[5] + 0.5 * probs[3]))
    if urgency_score >= 0.60:
        status = "HIGH PRIORITY — Escalate Immediately to Senior Supervisor"
    elif urgency_score >= 0.35:
        status = "ELEVATED — Flag for Priority Queue Monitoring"
    else:
        status = "STANDARD — Normal Automated Routing"
    return round(urgency_score * 100, 1), status


def predict_call_emotion(audio_path: str):
    if audio_path is None:
        return {}, "Please upload or record a .wav audio clip."

    model, scalers = load_inference_assets()
    y = load_and_standardize_audio(audio_path)
    feats = extract_features_from_waveform(y)

    mel = (feats["log_mel"] - scalers["mel_mean"]) / scalers["mel_std"]
    mel_batch = np.expand_dims(mel, axis=0)

    seq = scalers["seq_scaler"].transform(feats["seq_features"]).reshape(1, EXPECTED_FRAMES, 44)

    probs = model.predict([mel_batch, seq], verbose=0)[0]
    prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    top_idx = int(np.argmax(probs))
    urgency_pct, triage_decision = compute_triage_urgency(probs)
    summary = (
        f"Detected Emotion: {CLASS_NAMES[top_idx]} ({probs[top_idx]*100:.1f}%)\n"
        f"Call-Center Urgency Index: {urgency_pct}%\n"
        f"Triage Routing Decision: {triage_decision}"
    )
    return prob_dict, summary


def launch_gradio():
    demo = gr.Interface(
        fn=predict_call_emotion,
        inputs=gr.Audio(sources=["upload", "microphone"], type="filepath", label="Caller Audio Clip (.wav)"),
        outputs=[
            gr.Label(num_top_classes=8, label="Emotion Class Probabilities"),
            gr.Textbox(lines=4, label="Call Center Triage Assessment"),
        ],
        title="Real-Time Speech Emotion Recognition — Call Center Triage",
        description=(
            "CL461 AI Lab Project | Dual-Stream 2D-CNN + BiGRU fusing Log-Mel Spectrograms "
            "with frame-level Pitch (F0) and RMS Energy contours."
        ),
    )
    demo.launch()


if __name__ == "__main__":
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        probs, report = predict_call_emotion(sys.argv[1])
        print(report)
    else:
        launch_gradio()

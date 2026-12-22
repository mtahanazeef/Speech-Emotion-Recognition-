import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    top_k_accuracy_score,
    confusion_matrix,
    classification_report,
)

from src.config import (
    DATA_DIR,
    ARTIFACTS_DIR,
    RESULTS_DIR,
    CLASS_NAMES,
    DISTRESS_INDICES,
    RANDOM_SEED,
    BATCH_SIZE,
    EPOCHS,
)
from src.preprocessing import (
    parse_ravdess_metadata,
    load_and_standardize_audio,
    augment_waveform,
    extract_features_from_waveform,
)
from src.models import (
    build_svm_baseline,
    build_2d_cnn,
    build_dual_stream_cnn_bigru,
)


def set_seeds(seed: int = RANDOM_SEED):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def speaker_independent_split(df: pd.DataFrame):
    '''
    Partitions RAVDESS by Actor ID (18 train / 3 val / 3 test actors)
    to prevent speaker voice leakage across splits.
    '''
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_SEED)
    train_idx, temp_idx = next(gss1.split(df, df["label"], groups=df["actor_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_SEED)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["label"], groups=temp_df["actor_id"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    return train_df, val_df, test_df


def build_split_tensors(df: pd.DataFrame, augment: bool = False, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)
    mels, seqs, svms, labels = [], [], [], []

    for _, row in df.iterrows():
        y = load_and_standardize_audio(row["filepath"])
        feats = extract_features_from_waveform(y)
        mels.append(feats["log_mel"])
        seqs.append(feats["seq_features"])
        svms.append(feats["svm_vector"])
        labels.append(row["label"])

        if augment:
            for y_aug in augment_waveform(y, rng):
                aug_feats = extract_features_from_waveform(y_aug)
                mels.append(aug_feats["log_mel"])
                seqs.append(aug_feats["seq_features"])
                svms.append(aug_feats["svm_vector"])
                labels.append(row["label"])

    return (
        np.array(mels, dtype=np.float32),
        np.array(seqs, dtype=np.float32),
        np.array(svms, dtype=np.float32),
        np.array(labels, dtype=np.int64),
    )


def evaluate_predictions(y_true: np.ndarray, y_probs: np.ndarray, model_name: str) -> dict:
    y_pred = np.argmax(y_probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    top2 = top_k_accuracy_score(y_true, y_probs, k=2)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    distress_recall = float(np.mean([per_class_recall[i] for i in DISTRESS_INDICES]))

    print(f"\n=== {model_name} Test Evaluation (Unseen Speakers) ===")
    print(f"Accuracy:             {acc * 100:.2f}%")
    print(f"Top-2 Accuracy:       {top2 * 100:.2f}%")
    print(f"Macro F1-Score:       {macro_f1:.4f}")
    print(f"High-Distress Recall: {distress_recall * 100:.2f}% (Angry & Fearful)")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))

    return {
        "model": model_name,
        "accuracy": round(float(acc), 4),
        "top2_accuracy": round(float(top2), 4),
        "macro_f1": round(float(macro_f1), 4),
        "high_distress_recall": round(distress_recall, 4),
        "y_pred": y_pred,
    }


def plot_confusion_matrix(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8.5, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Emotion", fontsize=11)
    plt.ylabel("True Emotion", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_training_history(history, title, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
    axes[0].set_title(f"{title} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title(f"{title} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    set_seeds()
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("1. Parsing RAVDESS metadata...")
    df = parse_ravdess_metadata(DATA_DIR)
    train_df, val_df, test_df = speaker_independent_split(df)
    print(
        f"Actors -> Train: {sorted(train_df['actor_id'].unique())} | "
        f"Val: {sorted(val_df['actor_id'].unique())} | "
        f"Test: {sorted(test_df['actor_id'].unique())}"
    )

    print("2. Extracting features (applying augmentation strictly to training set)...")
    X_train_mel, X_train_seq, X_train_svm, y_train = build_split_tensors(train_df, augment=True)
    X_val_mel, X_val_seq, _, y_val = build_split_tensors(val_df, augment=False)
    X_test_mel, X_test_seq, X_test_svm, y_test = build_split_tensors(test_df, augment=False)

    # Fit Z-score scalers strictly on training features
    mel_mean = float(np.mean(X_train_mel))
    mel_std = float(np.std(X_train_mel) + 1e-8)
    X_train_mel = (X_train_mel - mel_mean) / mel_std
    X_val_mel = (X_val_mel - mel_mean) / mel_std
    X_test_mel = (X_test_mel - mel_mean) / mel_std

    seq_scaler = StandardScaler()
    n_tr, t_steps, n_feat = X_train_seq.shape
    X_train_seq = seq_scaler.fit_transform(X_train_seq.reshape(-1, n_feat)).reshape(n_tr, t_steps, n_feat)
    X_val_seq = seq_scaler.transform(X_val_seq.reshape(-1, n_feat)).reshape(X_val_seq.shape[0], t_steps, n_feat)
    X_test_seq = seq_scaler.transform(X_test_seq.reshape(-1, n_feat)).reshape(X_test_seq.shape[0], t_steps, n_feat)

    # Save preprocessing normalization statistics
    joblib.dump(
        {"mel_mean": mel_mean, "mel_std": mel_std, "seq_scaler": seq_scaler},
        os.path.join(ARTIFACTS_DIR, "feature_scalers.joblib"),
    )

    # Compute balanced class weights for Neutral class compensation
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    results_summary = []

    # 3A. Train & Evaluate RBF-SVM Baseline
    print("\n3A. Training RBF-SVM Baseline...")
    svm_model = build_svm_baseline()
    svm_model.fit(X_train_svm, y_train)
    svm_probs = svm_model.predict_proba(X_test_svm)
    svm_res = evaluate_predictions(y_test, svm_probs, "RBF-SVM Baseline")
    results_summary.append({k: v for k, v in svm_res.items() if k != "y_pred"})
    plot_confusion_matrix(
        y_test, svm_res["y_pred"],
        "Confusion Matrix — RBF-SVM Baseline",
        os.path.join(RESULTS_DIR, "cm_rbf_svm.png"),
    )

    # 3B. Train & Evaluate Standalone 2D-CNN
    print("\n3B. Training Standalone 2D-CNN...")
    cnn_model = build_2d_cnn()
    callbacks_cnn = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ]
    hist_cnn = cnn_model.fit(
        X_train_mel,
        y_train,
        validation_data=(X_val_mel, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks_cnn,
        verbose=1,
    )
    cnn_probs = cnn_model.predict(X_test_mel)
    cnn_res = evaluate_predictions(y_test, cnn_probs, "Standalone 2D-CNN")
    results_summary.append({k: v for k, v in cnn_res.items() if k != "y_pred"})
    plot_confusion_matrix(
        y_test, cnn_res["y_pred"],
        "Confusion Matrix — Standalone 2D-CNN",
        os.path.join(RESULTS_DIR, "cm_2d_cnn.png"),
    )
    plot_training_history(
        hist_cnn, "Standalone 2D-CNN", os.path.join(RESULTS_DIR, "history_2d_cnn.png")
    )

    # 3C. Train & Evaluate Proposed Dual-Stream CNN-BiGRU
    print("\n3C. Training Proposed Dual-Stream CNN-BiGRU...")
    dual_model = build_dual_stream_cnn_bigru()
    callbacks_dual = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
    ]
    hist_dual = dual_model.fit(
        [X_train_mel, X_train_seq],
        y_train,
        validation_data=([X_val_mel, X_val_seq], y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks_dual,
        verbose=1,
    )
    dual_probs = dual_model.predict([X_test_mel, X_test_seq])
    dual_res = evaluate_predictions(y_test, dual_probs, "Dual-Stream CNN-BiGRU")
    results_summary.append({k: v for k, v in dual_res.items() if k != "y_pred"})
    plot_confusion_matrix(
        y_test, dual_res["y_pred"],
        "Confusion Matrix — Dual-Stream CNN-BiGRU",
        os.path.join(RESULTS_DIR, "cm_dual_stream.png"),
    )
    plot_training_history(
        hist_dual, "Dual-Stream CNN-BiGRU", os.path.join(RESULTS_DIR, "history_dual_stream.png")
    )

    # Save best model and benchmark summary JSON
    dual_model.save(os.path.join(ARTIFACTS_DIR, "dual_stream_ser.keras"))
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json"), "w") as f:
        json.dump(results_summary, f, indent=2)

    print("\nAll models trained and artifacts saved to 'artifacts/' and 'results/'.")


if __name__ == "__main__":
    main()

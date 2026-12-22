import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from src.config import N_MELS, EXPECTED_FRAMES, NUM_CLASSES, INITIAL_LR, WEIGHT_DECAY


def build_svm_baseline() -> Pipeline:
    '''Model 1: Classical RBF-SVM baseline operating on 88-D aggregated acoustic stats.'''
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
    ])


def build_2d_cnn(input_shape=(N_MELS, EXPECTED_FRAMES, 1), num_classes=NUM_CLASSES) -> tf.keras.Model:
    '''Model 2: Standalone 2D-CNN operating solely on Log-Mel Spectrograms.'''
    inputs = layers.Input(shape=input_shape, name="log_mel_input")

    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Standalone_2D_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=INITIAL_LR, weight_decay=WEIGHT_DECAY),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_dual_stream_cnn_bigru(
    mel_shape=(N_MELS, EXPECTED_FRAMES, 1),
    seq_shape=(EXPECTED_FRAMES, 44),
    num_classes=NUM_CLASSES,
) -> tf.keras.Model:
    '''
    Model 3 (Proposed): Dual-Stream CNN-BiGRU Fusion Network.
    - Stream A: 2D-CNN encoder on Log-Mel Spectrograms (128-D spectral embedding)
    - Stream B: Bidirectional GRU encoder on frame-level MFCC + Prosodic contours (128-D temporal embedding)
    - Fusion Head: Concatenation (256-D) -> Dense(128) -> Dropout(0.35) -> Softmax(8)
    '''
    # Stream A: Spectral 2D-CNN Branch
    mel_input = layers.Input(shape=mel_shape, name="log_mel_input")
    a = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4))(mel_input)
    a = layers.BatchNormalization()(a)
    a = layers.Activation("relu")(a)
    a = layers.MaxPooling2D((2, 2))(a)

    a = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4))(a)
    a = layers.BatchNormalization()(a)
    a = layers.Activation("relu")(a)
    a = layers.MaxPooling2D((2, 2))(a)

    a = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4))(a)
    a = layers.BatchNormalization()(a)
    a = layers.Activation("relu")(a)
    spectral_emb = layers.GlobalAveragePooling2D(name="spectral_embedding")(a)

    # Stream B: Prosodic & MFCC Temporal BiGRU Branch
    seq_input = layers.Input(shape=seq_shape, name="prosodic_seq_input")
    b = layers.LayerNormalization()(seq_input)
    temporal_emb = layers.Bidirectional(
        layers.GRU(64, activation="tanh", recurrent_dropout=0.2, return_sequences=False),
        name="prosodic_temporal_embedding",
    )(b)

    # Joint Feature Fusion & Classification Head
    fused = layers.Concatenate(name="dual_stream_fusion")([spectral_emb, temporal_emb])
    z = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(fused)
    z = layers.Dropout(0.35)(z)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(z)

    model = models.Model(
        inputs=[mel_input, seq_input],
        outputs=outputs,
        name="Dual_Stream_CNN_BiGRU",
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=INITIAL_LR, weight_decay=WEIGHT_DECAY),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

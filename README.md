# Real-Time Speech Emotion Recognition for Automated Call Center Triage

**Course:** CL461 – Artificial Intelligence Lab (BSIT 6th Semester)  
**Institution:** Bahria University, Lahore Campus  
**Faculty:** Ms. Summaira Nosheen  

## Overview
This project implements a speaker-independent **Speech Emotion Recognition (SER)** pipeline using the **RAVDESS Emotional Speech Audio** dataset (1,440 `.wav` clips across 24 actors and 8 emotions). To overcome the limitations of single-feature classifiers, the proposed **Dual-Stream CNN-BiGRU** architecture fuses:
1. **Spectral Stream (2D-CNN):** Extracts timbral and harmonic patterns from 2D Log-Mel Spectrograms (`128 × 151 × 1`).
2. **Prosodic Stream (Bidirectional GRU):** Tracks temporal pitch (`F0`), RMS energy, spectral roll-off, zero-crossing rate, and 40 frame-level MFCCs (`151 × 44`).

Predicted emotion probabilities are mapped into a **Call-Center Urgency & Escalation Index** to flag angry or distressed callers in real time.

## Directory Structure
```text
CL461_SER_Project/
├── CL461_Speech_Emotion_Recognition_Colab.ipynb   # Ready-to-run Google Colab Notebook
├── app.py                                         # Gradio Web UI & CLI Triage Inference App
├── requirements.txt                               # Python dependencies
├── README.md                                      # Project documentation
├── src/
│   ├── __init__.py
│   ├── config.py                                  # Audio, feature, and training hyperparameters
│   ├── preprocessing.py                           # Metadata parsing, silence trim, augmentation, feature extraction
│   ├── models.py                                  # RBF-SVM, Standalone 2D-CNN, and Dual-Stream CNN-BiGRU
│   └── train_and_evaluate.py                      # Speaker-grouped training, evaluation & plotting pipeline
└── results/                                       # Saved confusion matrices, curves & benchmark metrics
```

## Setup & Execution

### Option A: Run in Google Colab (Recommended)
1. Upload `CL461_Speech_Emotion_Recognition_Project.zip` to [Google Colab](https://colab.research.google.com/) and run `!unzip CL461_Speech_Emotion_Recognition_Project.zip && %cd CL461_SER_Project`.
2. Open `CL461_Speech_Emotion_Recognition_Colab.ipynb` and enable GPU acceleration (`Runtime -> Change runtime type -> T4 GPU`).
3. Upload your `kaggle.json` API token when prompted (or mount Google Drive containing the RAVDESS dataset) and run all cells top-to-bottom.

### Option B: Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the [RAVDESS Emotional Speech Audio dataset](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) and extract `Actor_01` through `Actor_24` into `data/ravdess/`.
3. Train and evaluate all three models (RBF-SVM, 2D-CNN, and Dual-Stream CNN-BiGRU):
   ```bash
   python -m src.train_and_evaluate
   ```
4. Launch the interactive Call Center Triage web interface:
   ```bash
   python app.py
   ```

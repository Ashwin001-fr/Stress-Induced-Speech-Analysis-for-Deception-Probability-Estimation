# Stress-Induced Speech Analysis for Deception Probability Estimation

A complete end-to-end academic ML research project that estimates the probability
of deception from speech audio by analysing acoustic correlates of vocal stress.

---

## Project Overview

This system implements the **Voice Stress Analysis (VSA)** hypothesis: deception
activates the sympathetic nervous system, which manifests as measurable changes
in the acoustic properties of speech. By extracting and analysing these features,
machine learning models can estimate a continuous deception probability in [0.0, 1.0].

### Deception Probability Interpretation

| Range     | Label      | Meaning                        |
|-----------|------------|--------------------------------|
| 0.0 – 0.3 | Truthful   | Low stress indicators          |
| 0.3 – 0.6 | Uncertain  | Moderate stress — ambiguous    |
| 0.6 – 1.0 | Deceptive  | High stress indicators present |

---

## Theoretical Background

### Voice Stress Analysis (VSA)

Deception requires significant cognitive effort and emotional suppression. This
activates the **sympathetic nervous system**, which:

1. Increases tension in laryngeal muscles → **elevated F0 (pitch)**
2. Causes pitch micro-tremors → **higher jitter** (pitch period perturbation)
3. Creates amplitude instability → **higher shimmer** (amplitude perturbation)
4. Introduces more aperiodic noise → **lower HNR** (harmonics-to-noise ratio)
5. Produces speech hesitations → **pause patterns**

### Mel-Frequency Cepstral Coefficients (MFCC)

MFCCs represent the spectral envelope of speech on a perceptually weighted scale.
They are robust, compact representations widely used in speech recognition and
speaker characterisation. The delta (velocity) and delta-delta (acceleration)
features capture temporal dynamics that reveal stress-induced speech irregularities.

### Key Acoustic Stress Indicators

| Feature   | Truthful          | Deceptive          | Physiological Basis              |
|-----------|-------------------|--------------------|----------------------------------|
| F0 mean   | 100–180 Hz        | 180–280 Hz         | Increased laryngeal tension      |
| F0 std    | 2–8 Hz            | 15–40 Hz           | Micro-tremors from arousal       |
| Jitter    | 0.1%–0.5%         | 1%–3%              | Pitch period instability         |
| Shimmer   | 1%–3%             | 4%–8%              | Amplitude envelope fluctuation   |
| HNR       | 20–30 dB          | 5–15 dB            | Voice quality / breathiness      |

---

## Dataset Description

The dataset is **entirely synthetic**, generated to simulate the acoustic properties
of stressed vs. non-stressed speech.

- **500 samples** total: 250 Truthful (label=0), 250 Deceptive (label=1)
- **Duration**: 3 seconds per sample at 22050 Hz sample rate
- **Format**: 16-bit PCM WAV files

### Signal Model

Each clip is a harmonic series with N=10 sinusoidal components:

```
s(t) = Σ_{n=1}^{10}  (1/n) · A_n(t) · sin(n · φ(t))  +  ε(t)
```

Where φ(t) is computed via phase accumulation from a slowly-varying F0 trajectory
(realistic jitter), A_n(t) is a shimmer-modulated amplitude envelope, and ε(t) is
Gaussian noise (controls HNR). Deceptive samples additionally include random silence
inserts simulating speech hesitations.

---

## Feature Extraction Pipeline

~103 features are extracted per sample:

| Group            | Count | Features                                    |
|------------------|-------|---------------------------------------------|
| MFCC             | 26    | 13 coefficients × (mean, std)               |
| Delta MFCC       | 26    | Spectral velocity × (mean, std)             |
| Delta-Delta MFCC | 26    | Spectral acceleration × (mean, std)         |
| Spectral         | 9     | Centroid, bandwidth, rolloff, flatness, Mel |
| Prosodic (VSA)   | 9     | F0 stats, jitter, shimmer, HNR, speech rate |
| Time-Domain      | 6     | ZCR, RMS, energy variance/entropy           |
| Stress Score     | 1     | Weighted composite stress indicator         |

The **Stress Score** is:
```
stress = 0.30 · norm(F0_std) + 0.25 · norm(jitter) + 0.25 · norm(shimmer) + 0.20 · (1 - norm(HNR))
```

---

## Model Architectures

### Classical Models (scikit-learn / XGBoost)

1. **SVM** — RBF kernel, GridSearchCV-tuned (C, gamma)
2. **Random Forest** — 100 trees, balanced via SMOTE
3. **XGBoost** — 100 estimators, lr=0.1, max_depth=6
4. **Gradient Boosting** — 100 estimators, lr=0.1
5. **Logistic Regression** — L2 regularisation, lbfgs
6. **K-Nearest Neighbours** — k=5
7. **Gaussian Naive Bayes**

### LSTM Deep Learning Model (TensorFlow/Keras)

```
Input: MFCC sequence (130 frames × 13 features)
  → LSTM(128, return_sequences=True) + Dropout(0.3)
  → LSTM(64,  return_sequences=False) + Dropout(0.3)
  → Dense(64, ReLU) + BatchNormalization
  → Dense(32, ReLU) + Dropout(0.2)
  → Dense(1,  Sigmoid)    ← Deception Probability ∈ [0, 1]
```

### Soft-Voting Ensemble

Averages probability estimates from SVM + RF + XGBoost + GradientBoosting + LSTM.

---

## Expected Results

| Model              | Accuracy  | F1-Score  | AUC       |
|--------------------|-----------|-----------|-----------|
| SVM (RBF)          | 0.82–0.88 | 0.81–0.87 | 0.88–0.94 |
| Random Forest      | 0.83–0.89 | 0.82–0.88 | 0.89–0.95 |
| XGBoost            | 0.84–0.90 | 0.83–0.89 | 0.90–0.96 |
| LSTM               | 0.80–0.87 | 0.79–0.86 | 0.87–0.93 |
| **Ensemble**       | **0.85–0.92** | **0.84–0.91** | **0.91–0.97** |

*(Results on synthetic data; higher than real-world performance is expected)*

---

## Project Structure

```
stress_deception_project/
├── main.py                         ← Master runner
├── config.py                       ← Central configuration
├── requirements.txt
├── README.md
│
├── data/                           ← Generated audio & features
│   ├── truthful/*.wav              (250 files)
│   ├── deceptive/*.wav             (250 files)
│   ├── metadata.csv
│   ├── features.csv
│   ├── lstm_sequences.npy
│   └── lstm_labels.npy
│
├── dataset/
│   ├── generate_synthetic_dataset.py
│   └── dataset_info.md
│
├── features/
│   ├── feature_extractor.py
│   └── feature_descriptions.md
│
├── models/
│   ├── classical_models.py
│   ├── lstm_model.py
│   ├── ensemble_model.py
│   └── saved/                      ← Trained model artefacts
│       ├── SVM.pkl, RandomForest.pkl, ...
│       ├── lstm_model.h5
│       ├── scaler.pkl
│       └── feature_names.pkl
│
├── training/
│   ├── train_classical.py
│   ├── train_lstm.py
│   └── evaluate.py
│
├── visualization/
│   ├── plot_features.py
│   ├── plot_results.py
│   └── stress_analysis_dashboard.py
│
├── utils/
│   ├── preprocessing.py
│   └── helpers.py
│
├── reports/
│   ├── generate_report.py
│   ├── deception_analysis_report.pdf   ← Generated
│   └── stress_analysis_dashboard.html ← Generated
│
└── visualizations/                 ← Generated PNG plots
    ├── mfcc_heatmap.png
    ├── f0_comparison.png
    ├── jitter_shimmer.png
    ├── stress_score_distribution.png
    ├── correlation_heatmap.png
    ├── mel_spectrograms.png
    ├── pca_scatter.png
    ├── tsne_scatter.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    ├── pr_curves.png
    ├── model_comparison.png
    ├── shap_xgboost.png
    └── metrics_heatmap.png
```

---

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note**: TensorFlow may require Python 3.8–3.11. For CPU-only:
> `pip install tensorflow-cpu`

### 2. Run the Full Pipeline

```bash
python main.py
```

This runs all 10 steps automatically:
1. Generate 500 synthetic audio samples
2. Extract 103 features per sample
3. Train 7 classical classifiers (+ SVM GridSearchCV)
4. Train LSTM model (50 epochs, early stopping)
5. Run soft-voting ensemble
6. Full evaluation (ROC, PR curves, SHAP, cross-validation)
7. Feature visualisations (MFCC, F0, t-SNE, PCA, ...)
8. Results plots (confusion matrices, comparison bar chart)
9. Interactive Plotly dashboard (HTML)
10. PDF research report

### 3. Quick Runs (Skip Steps)

```bash
# Use existing audio data, skip generation:
python main.py --skip-dataset

# Use existing trained models, skip training:
python main.py --skip-training

# Only regenerate report and dashboard:
python main.py --report-only

# Skip slow LSTM training:
python main.py --no-lstm

# Skip interactive dashboard:
python main.py --no-dashboard
```

### 4. Individual Scripts

```bash
# Generate dataset only
python dataset/generate_synthetic_dataset.py

# Extract features only
python features/feature_extractor.py

# Train classical models
python training/train_classical.py

# Train LSTM
python training/train_lstm.py

# Run evaluation
python training/evaluate.py

# Generate plots
python visualization/plot_features.py

# Build dashboard
python visualization/stress_analysis_dashboard.py

# Generate PDF
python reports/generate_report.py
```

---

## Output Files

After a full run:

| File | Description |
|------|-------------|
| `reports/deception_analysis_report.pdf` | Full PDF research report |
| `reports/stress_analysis_dashboard.html` | Interactive Plotly dashboard |
| `visualizations/*.png` | All static analysis plots |
| `models/saved/*.pkl` | Trained classical models |
| `models/saved/lstm_model.h5` | Trained LSTM model |
| `data/features.csv` | Extracted feature matrix |
| `data/metadata.csv` | Dataset metadata |

---

## References

1. **Fernandes, S., & Ullah, I. (2021).** A Review on Audio-Based Deception Detection Using Machine Learning Techniques. *IEEE Access*.

2. **Al-Dhaher, A., et al. (2024).** Speech-Based Deception Detection using Deep Learning on Arabic Speech Corpus. *Int. J. Speech Technology*.

3. **ERNN (2023).** Enhanced Recurrent Neural Network for Speech Stress Analysis via Jitter/Shimmer Feature Modelling.

4. **Davis, S. B., & Mermelstein, P. (1980).** Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences. *IEEE TASSP*, 28(4).

5. **Lundberg, S. M., & Lee, S. I. (2017).** A Unified Approach to Interpreting Model Predictions. *NeurIPS*.

6. **Ekman, P., O'Sullivan, M., & Frank, M. G. (1999).** A Few Can Catch a Liar. *Psychological Science*, 10(3), 263–266.

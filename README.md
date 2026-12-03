# 🏥 ICU Sepsis Early Warning System
### PhysioNet / Computing in Cardiology Challenge 2019

An end-to-end clinical time-series machine learning system designed to predict sepsis onset in ICU patients hours before clinical deterioration. Built using the official PhysioNet/CinC Challenge 2019 dataset, the system combines GPU-accelerated XGBoost, PyTorch LSTM, GRU, and a validation-calibrated ensemble with an interactive Streamlit ICU monitoring dashboard.

The project focuses on **causal time-series modelling, zero-leakage preprocessing, early-warning prediction, and clinically interpretable model outputs.**

> **Research & Educational Prototype:** This project is not validated or cleared for clinical diagnosis or patient care.

---

## Overview

Sepsis is a life-threatening condition where early recognition and intervention are critical. However, its onset can be difficult to identify because clinical deterioration often develops gradually across multiple vital signs and laboratory measurements.

This project implements a machine learning pipeline that analyzes hourly ICU observations to estimate the probability of sepsis and generate early-warning alerts.

The system follows the official PhysioNet 2019 data schema and evaluates models using the challenge's Clinical Utility Score alongside conventional classification metrics.

### Project Highlights

- **40,336 ICU patient stays** supported through the PhysioNet 2019 dataset.
- Three independently trained models: XGBoost, LSTM, and GRU.
- Validation-calibrated ensemble combining all three models.
- Strictly causal preprocessing with patient-level data splitting.
- 308 engineered tabular features and 86 sequential input features.
- GPU-accelerated model training using an NVIDIA RTX 3050 6GB.
- Interactive ICU triage and bedside monitoring dashboard.
- Per-hour TreeSHAP explanations for XGBoost predictions.
- Synthetic ICU cohort generation for immediate testing without downloading the complete dataset.

---

![ICU Ward Triage Board](docs/screenshots/1.png)

![Live Bedside Monitor](docs/screenshots/2.png)

![Model Benchmarks](docs/screenshots/3.png)


## Key Features

| Feature | Implementation |
|---|---|
| Time-series prediction | Hourly ICU observations |
| Tabular modelling | XGBoost |
| Sequential modelling | LSTM and GRU |
| Ensemble learning | Validation-calibrated probability blending |
| Feature engineering | 308 tabular features |
| Sequential inputs | 86 features, 12-hour lookback |
| Missing data handling | Forward fill, population median fallback |
| Explainability | Per-hour TreeSHAP |
| Evaluation | PhysioNet Utility, AUROC, AUPRC, F1 |
| Alert calibration | Validation-optimized thresholds |
| Visualization | Streamlit and Plotly |
| GPU acceleration | CUDA and PyTorch AMP |

### Zero-Leakage Causal Preprocessing

A major design consideration is ensuring that predictions at hour `t` never use information from future hours.

The preprocessing pipeline implements:

- Patient-level stratified train/validation/test splitting.
- Per-patient forward-fill imputation.
- Training-population median fallback for missing measurements.
- Observation masks and time-since-last-measurement (TSLM).
- Six-hour measurement frequency statistics.
- Causal rolling statistics over 3, 6, and 12-hour windows.
- Lag-based velocity and change features.
- Patient-relative expanding baseline deviations.
- Derived physiological ratios and bedside clinical score proxies.

The causal preprocessing implementation is verified through unit tests that ensure truncating future observations does not change previously calculated features.

**Dataset split:**

| Split | Patient stays |
|---|---:|
| Training | 26,217 |
| Validation | 6,051 |
| Held-out Test | 8,068 |
| **Total** | **40,336** |

No patient overlap exists between the three splits.

---

## Architecture & Pipeline

The system follows a modular machine learning pipeline, from raw ICU observations to calibrated sepsis risk predictions.

### Processing Pipeline

```text
             PhysioNet 2019 Dataset
               training_setA
               training_setB
                      |
                      v
              Data Loading
             Patient-level Split
                      |
                      v
           Causal Preprocessing
                      |
          +-----------+-----------+
          |                       |
          v                       v
    Tabular Features        Sequential Features
       308 Features           86 Features
          |                       |
          v                       v
       XGBoost               PyTorch Models
                                |
                         +------+------+
                         |             |
                         v             v
                        LSTM          GRU
                         |             |
                         +------+------+
                                |
                                v
                      Probability Ensemble
                                |
                                v
                       Validation Calibration
                                |
                                v
                      Sepsis Risk Prediction
                                |
                                v
                     Interactive ICU Dashboard
```

### 1. Dataset and Preprocessing

The preprocessing module converts raw patient `.psv` files into causal feature representations.

**Physiological feature engineering includes:**

- Shock Index (HR/SBP)
- Pulse Pressure
- HR/MAP Ratio
- SpO2/FiO2
- BUN/Creatinine Ratio
- SIRS Score
- qSOFA Proxy
- NEWS2 Vital Proxy
- SOFA Organ-Dysfunction Proxy

The pipeline produces:

- 308 tabular features for XGBoost.
- 86 standardized hourly features for LSTM and GRU.
- 12-hour causal lookback sequences.

RNN sequences use memory-efficient on-the-fly window indexing instead of materializing large 3D tensors, reducing memory requirements from over 5 GB to approximately 392 MB.

### 2. XGBoost

The tabular prediction model uses histogram-based gradient boosting.

Implementation details:

- Histogram tree construction (`tree_method="hist"`).
- CUDA GPU acceleration.
- Maximum bin size of 128.
- Square-root-dampened class imbalance weighting.
- Validation-based early stopping.
- Validation AUPRC and log-loss monitoring.
- Per-hour TreeSHAP explanations using `pred_contribs`.

### 3. LSTM and GRU

Two independent recurrent neural network architectures are implemented using PyTorch.

Both models use:

- Two recurrent layers.
- Hidden dimension of 64.
- Input LayerNorm.
- GELU projection.
- Learnable Temporal Attention Pooling.
- 12-hour causal lookback windows.
- CUDA Automatic Mixed Precision (AMP).

### 4. Calibrated Ensemble

The ensemble combines the predictions of all three models using a validation-optimized convex probability blend.

**Learned ensemble weights:**

| Model | Weight |
|---|---:|
| XGBoost | 60% |
| LSTM | 15% |
| GRU | 25% |

The alert probability threshold is independently tuned using the validation cohort to maximize the official PhysioNet 2019 Clinical Utility Score.

---

## Dataset & Evaluation Results

### PhysioNet / CinC Challenge 2019

The project supports the official PhysioNet 2019 dataset, including `training_setA` and `training_setB`.

**Dataset characteristics:**

| Metric | Value |
|---|---:|
| Total ICU patient stays | 40,336 |
| Sepsis patient stays | 2,932 |
| Sepsis prevalence | 7.3% |
| Total patient-hours | 1,552,210 |
| Mean ICU length of stay | 38.5 hours |
| Clinical features | 40 + SepsisLabel |

**Feature schema:**

- 8 hourly vital signs: HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2.
- 26 laboratory variables: Lactate, WBC, Creatinine, Platelets, Bilirubin, BUN, pH, Glucose, and others.
- 6 demographic and stay-related features: Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS.

**Important labeling convention:**

Under the PhysioNet 2019 protocol, `SepsisLabel = 1` begins six hours before the clinical sepsis onset (`t_sepsis`).

The official utility function rewards early alerts, particularly those occurring 6–12 hours before clinical onset, while penalizing false alarms and missed cases.

### Held-Out Test Set Performance

All metrics below are evaluated on the held-out test cohort of 8,068 ICU stays.

| Metric | XGBoost | LSTM | GRU | Ensemble |
|---|---:|---:|---:|---:|
| PhysioNet Utility | **0.4152** | 0.3682 | 0.3597 | 0.4139 |
| AUROC | 0.8410 | 0.8127 | 0.8177 | **0.8443** |
| AUPRC | 0.1151 | 0.1041 | 0.0993 | **0.1204** |
| F1 | **0.1334** | 0.1254 | 0.1213 | 0.1292 |
| Patient Recall | **81.4%** | 77.0% | 74.7% | 81.1% |
| Early Warning | **77.1%** | 72.0% | 68.3% | 75.8% |
| False Alarm Beds | 34.1% | 35.0% | 31.8% | **32.8%** |
| Median Lead Time | 12h | 12h | 12h | 12h |
| Validation Threshold | 0.15 | 0.18 | 0.17 | 0.15 |

**Key observations:**

- XGBoost achieved the highest individual model Clinical Utility Score (0.4152).
- The ensemble achieved the highest AUROC (0.8443) and AUPRC (0.1204).
- The ensemble maintained 81.1% patient recall.
- The ensemble reduced false-alarm beds to 32.8%, compared with 34.1% for XGBoost.
- All four configurations achieved a median warning lead time of 12 hours.

The ensemble provides a competitive balance between discrimination, early detection, and false-alarm performance, although XGBoost retains the highest overall utility score.

---

## Interactive ICU Dashboard

The application is built using **Streamlit and Plotly**, providing an interactive environment for exploring predictions, monitoring simulated bedside observations, and comparing model performance.

### Dashboard Screenshots

The dashboard is divided into four main sections.

### 1. ICU Ward Triage Board

Ranks held-out ICU patient stays according to their peak predicted sepsis risk.

Features include:

- Monitored ICU bed count.
- Active sepsis alerts.
- Early detections.
- Median advance warning.
- False alarm bed rate.
- Patient-level risk ranking and clinical onset information.

### 2. Live Bedside Monitor

An hour-by-hour patient monitoring interface with a simulated bedside clock.

Features include:

- Patient selection and hourly playback.
- Jump to First Alert and View Full Stay controls.
- LOW, WATCH, HIGH, and CRITICAL risk tiers.
- Adjustable alert probability threshold.
- Multi-model risk trajectory overlays.
- Vital sign and laboratory trend visualization.
- Shock Index and other derived physiological indicators.
- Out-of-range vital anomaly table.
- Surviving Sepsis 1-hour bundle review checklist.
- Per-hour XGBoost TreeSHAP feature explanations.

### 3. Upload PhysioNet Patient Data

Upload a custom ICU patient stay in `.psv` or `.csv` format and run it through the inference pipeline.

This allows the system to evaluate individual patient records without manually modifying the training dataset.

### 4. Model Benchmarks

A dedicated model comparison interface containing:

- Held-out test performance metrics.
- Grouped model comparison charts.
- Top 15 global XGBoost features.
- Learned ensemble weights.
- LSTM and GRU validation AUPRC curves.

### Alert Engine Configuration

The dashboard provides configurable inference controls:

| Setting | Description |
|---|---|
| Active Predictor | Ensemble, XGBoost, LSTM, or GRU |
| Alert Threshold | Adjustable prediction probability |
| Risk Smoothing | 1–4 hour smoothing window |
| Sustained Alert Rule | 1–3 consecutive hours |
| Ground Truth | Retrospective onset visualization |

The dashboard also supports a physiologically grounded synthetic ICU cohort, allowing the application to be explored without downloading the complete PhysioNet dataset.

---

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python 3.12 |
| Machine Learning | XGBoost, scikit-learn |
| Deep Learning | PyTorch |
| GPU Acceleration | CUDA, Automatic Mixed Precision |
| Data Processing | NumPy, pandas, SciPy |
| Model Explainability | XGBoost TreeSHAP |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Serialization | joblib |
| Testing | Python unittest |

**Training Hardware**

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM).
- PyTorch: 2.14.0+cu130.
- XGBoost: 3.4.1 with CUDA support.

---

## Project Structure

```text
ICU-Sepsis-Early-Warning-System/
│
├── app.py
├── train.py
├── config.py
├── requirements.txt
│
├── src/
│   ├── data_loader.py
│   ├── synthetic_data.py
│   ├── preprocessing.py
│   ├── metrics.py
│   ├── inference.py
│   │
│   └── models/
│       ├── xgb_model.py
│       ├── rnn_models.py
│       └── ensemble.py
│
├── tests/
│   └── test_pipeline.py
│
├── data/
│   └── .cache/
│
├── artifacts/
│   ├── trained models
│   ├── preprocessor
│   ├── evaluation_report.json
│   └── test_manifest.json
│
└── README.md
```

### Core Modules

| File | Responsibility |
|---|---|
| `config.py` | PhysioNet schema, clinical reference ranges, and defaults |
| `train.py` | End-to-end training, evaluation, caching, and artifact export |
| `app.py` | Streamlit ICU dashboard |
| `src/data_loader.py` | Parallel `.psv` loading and patient-level splitting |
| `src/synthetic_data.py` | Synthetic ICU cohort generation |
| `src/preprocessing.py` | Causal feature engineering and sequence preprocessing |
| `src/metrics.py` | Official utility score and evaluation metrics |
| `src/inference.py` | Unified prediction, alert smoothing, and TreeSHAP |
| `src/models/xgb_model.py` | GPU-accelerated XGBoost implementation |
| `src/models/rnn_models.py` | LSTM and GRU architectures |
| `src/models/ensemble.py` | Validation-calibrated ensemble |
| `tests/test_pipeline.py` | Unit and integration tests |

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/ICU-Sepsis-Early-Warning-System.git

cd ICU-Sepsis-Early-Warning-System
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU training, ensure your PyTorch and XGBoost installations are compatible with your CUDA environment.

### 4. Train on Synthetic Data

The project includes a synthetic ICU cohort generator, allowing the pipeline to run without downloading the complete PhysioNet dataset.

```bash
python train.py
```

### 5. Train on PhysioNet 2019

Download the official PhysioNet/CinC Challenge 2019 dataset and arrange the patient `.psv` files into the expected directories.

```text
data/
├── training_setA/
│   ├── p000001.psv
│   ├── p000002.psv
│   └── ...
│
└── training_setB/
    ├── p000001.psv
    ├── p000002.psv
    └── ...
```

Run training:

```bash
python train.py --physionet --epochs 12
```

Alternatively, specify the dataset directories directly:

```bash
python train.py \
    --data-dir data/training_setA data/training_setB \
    --epochs 12
```

### 6. Run Tests

```bash
python -m unittest tests/test_pipeline.py -v
```

The test suite covers:

- Dataset formatting.
- Strict temporal causality.
- Clinical utility calculations.
- End-to-end pipeline execution.

### 7. Launch the ICU Dashboard

```bash
streamlit run app.py --server.fileWatcherType none
```

Open the local Streamlit URL displayed in the terminal to interact with the dashboard.

---

## Evaluation Methodology

The system uses multiple evaluation metrics because conventional classification accuracy alone is insufficient for an imbalanced, time-sensitive sepsis prediction problem.

**Clinical Utility Score:** Evaluates the timing and usefulness of alerts under the PhysioNet 2019 scoring convention.

**AUROC:** Measures the ability to distinguish positive and negative observations across thresholds.

**AUPRC:** Evaluates precision-recall performance, particularly important given the relatively low sepsis prevalence.

**F1 Score:** Measures the balance between precision and recall.

**Patient Recall:** Measures the proportion of sepsis-positive patient stays identified by the model.

**Early Warning:** Measures the proportion of sepsis cases detected before clinical onset.

**False Alarm Beds:** Measures the proportion of non-sepsis patient stays receiving false alerts under the evaluation procedure.

**Median Lead Time:** Measures the median advance warning time relative to clinical onset.

Alert thresholds are selected using validation data rather than the held-out test cohort.

---

## Clinical Disclaimer

This project is an independent research and educational machine learning prototype developed using the PhysioNet/CinC Challenge 2019 dataset.

It is intended for experimentation with clinical time-series modelling, machine learning evaluation, explainability, and interactive visualization.

**This system:**

- Is not a certified medical device.
- Has not undergone prospective clinical validation.
- Is not approved for clinical diagnosis or treatment decisions.
- Must not be used to replace healthcare professionals or established clinical protocols.
- May generate false positives and false negatives.

All predictions and dashboard alerts are experimental outputs and must not be interpreted as actual clinical recommendations.

---

## Acknowledgements & References

- [PhysioNet](https://physionet.org/)
- [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Documentation](https://plotly.com/python/)

---

**Built as a research project exploring machine learning, temporal modelling, and early-warning systems in critical care environments.**

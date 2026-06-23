# ECG Arrhythmia Detection System — ECGNet-1D

A complete, production-style pipeline: dataset analysis → preprocessing →
feature engineering → a lightweight FPGA-oriented neural network →
training/evaluation → INT8 quantization → hardware export → a full-stack
web application for testing, with an FPGA acceleration path wired in for
the future.

**Trained result: 96.2% test accuracy, 0.994 AUC, 14.4 KB quantized model,
75% memory reduction, 2× inference speedup, <0.01% accuracy loss from
quantization.**

---

## 1. Datasets used

Two of the four uploaded files contained usable beat-level data
(the other two — `MIT-BIH_Arrhythmia_Database.csv` and
`INCART_2-lead_Arrhythmia_Database.csv` — were not present/usable in
this run; see `dataset/dataset_report.md` for the exact per-file
breakdown actually loaded):

| Source | Rows |
|---|---|
| MIT-BIH Supraventricular Arrhythmia Database | 184,428 |
| Sudden Cardiac Death Holter Database | 502,808 |
| **Combined (pre-cleaning)** | **687,236 beats, 32 features, 2-lead** |

Each row is one heartbeat described by 32 engineered features per
2-lead recording (RR intervals, P/Q/R/S/T peak amplitudes, interval
durations, 5-point QRS morphology) — **not** raw waveform samples.
This shaped every downstream phase: the "1D CNN" operates on this
32-length feature vector as its input signal, and "ECG images" are
*reconstructed* waveforms rendered from these features for visual/
upload-testing purposes, not literal scope traces.

Class distribution is realistically imbalanced (687,236 rows before
the Phase 3 corrupted-record filter, which drops rows with no usable
QRS morphology in either lead, leaving 611,019 clean rows):

| Class | Meaning | Share |
|---|---|---|
| N | Normal beat | 82.3% |
| VEB | Ventricular ectopic beat | 3.6% |
| SVEB | Supraventricular ectopic beat | 2.0% |
| Q | Unknown / paced beat | 1.0% |
| F | Fusion beat | 0.03% |

(Remaining ~11% of rows lack a `type` label or fall outside the five
AAMI classes and are excluded — see `dataset/dataset_report.md` for
the exact figures actually produced in this run.)

## 2. Pipeline phases (offline / training side)

| Phase | Script | Output |
|---|---|---|
| 1. Dataset analysis | `dataset/phase1_analysis.py` | `dataset/dataset_report.{json,md}`, plots |
| 2. ECG image generation | `dataset/phase2_image_generation.py` | `dataset_images/{train,val,test}/<class>/*.png`, `image_labels.csv` |
| 3. Preprocessing | `preprocessing/phase3_preprocessing.py` | `preprocessing/preprocessed_data.csv`, scaler, before/after plots |
| 4. Feature engineering | `preprocessing/phase4_feature_engineering.py` | `preprocessing/feature_engineered_data.csv`, importance plots |
| 5. Model architecture | `models/ecgnet1d.py` | `models/architecture_info.json` |
| 6. Training | `training/phase6_training.py` | `models/best_model.pkl`, `training/training_report.json`, curves/CM plots |
| 7+8. Quantization & FPGA export | `evaluation/phase7_8_optimization.py` | `exports/ecgnet_int8.pkl`, `exports/ecgnet_weights.{json,h}`, `exports/fpga_deployment_report.json` |
| 9. Web application | `webapp/` | see `webapp/README.md` |

Run them in order from the project root:
```bash
python3 dataset/phase1_analysis.py
python3 dataset/phase2_image_generation.py
python3 preprocessing/phase3_preprocessing.py
python3 preprocessing/phase4_feature_engineering.py
python3 models/ecgnet1d.py
python3 training/phase6_training.py
python3 evaluation/phase7_8_optimization.py
```

## 3. Model architecture

**Framework note:** PyTorch/TensorFlow were unavailable in this
execution sandbox (no network access for `pip install torch`).
`ECGNet-1D` is implemented as an `sklearn.neural_network.MLPClassifier`
with an architecture chosen to mirror what the brief's 1D-CNN spec
would reduce to for this 32-length, non-sequential feature input:

```
Input (32 features)
  → Dense(128, ReLU)
  → Dense(64,  ReLU)
  → Dense(32,  ReLU)
  → Dense(5,   Softmax)
```

- **14,725 parameters** — well inside the brief's "low parameter count" target
- **57.5 KB FP32 / 14.4 KB INT8** model size
- Only Dense + ReLU + Softmax — the same operation set Conv1D/BN/Pool
  collapse to once kernel size effectively spans the whole 32-length
  input (no spatial structure to exploit with strided convolution at
  this feature, not waveform-sample, resolution)
- All four FPGA targets from the brief (Artix-7, Zynq-7020, Kria K26,
  Cyclone V) are estimated as comfortably fitting in
  `exports/fpga_deployment_report.json`

A `Random Forest` baseline (also trained) is reported alongside for
comparison but was not selected — it's not FPGA-deployable in the
same lightweight sense.

## 4. Results

| Metric | FP32 | INT8 |
|---|---|---|
| Test accuracy | 96.19% | 96.20% |
| Test F1 (weighted) | 0.9679 | 0.9679 |
| Test AUC | 0.9943 | — |
| Model size | 57.5 KB | 14.4 KB (-75%) |
| Inference latency | 0.105 ms | 0.052 ms (2.0× faster) |

See `training/plots/` and `exports/plots/` for confusion matrices,
ROC/training curves, and the quantization comparison chart.

## 5. Web application

A full Flask + React testing/demo application lives in `webapp/`,
including the `InferenceEngine` abstraction (`SoftwareInferenceEngine`
active today, `FPGAInferenceEngine` placeholder with four transport
templates for later), admin dashboard, SQLite logging, Docker/Nginx
deployment, and test suites. **See `webapp/README.md` for full
details — that document is the authority on the web app; this file
covers the offline ML pipeline that feeds it.**

## 6. Known limitations (stated plainly, not hidden)

- **No raw ECG waveform samples were in the source data** — only
  pre-extracted beat features. The 1D CNN-vs-MLP architecture choice
  and the "image generation" step are both consequences of this; see
  the framework note above and `dataset/dataset_report.md`.
- **The web app's image→feature extractor is a deterministic
  geometric heuristic**, not a learned image model (see
  `webapp/backend/app/services/image_preprocessing.py`). It exercises
  the full upload→predict pipeline correctly, but its feature
  estimates from an arbitrary uploaded photo won't match the
  precision of the original CSV-derived features the model was
  trained on. This is the right tradeoff for a *testing/demo* app per
  the brief, but it is not a clinical-grade image classifier.
- **Two of the four uploaded CSVs were not used** because they were
  not present/loadable in this run — see `dataset/dataset_report.md`
  for exactly what was loaded.
- **PyTorch/TensorFlow and FastAPI/SQLAlchemy were unavailable**
  (sandbox has no outbound network for `pip`/`npm install`). scikit-learn
  and Flask were used instead, with architecture and contracts designed
  to port cleanly if those frameworks become available.
EOF

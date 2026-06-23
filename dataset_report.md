# ECG Arrhythmia Dataset — Analysis Report

## Dataset Overview
| Metric | Value |
|--------|-------|
| Total Samples | 687,236 |
| Number of Features | 32 (32 engineered features, 2 leads) |
| Number of Classes | 5 |
| ECG Leads | 2 |
| Missing Values | 4,165,746 (17.319%) |
| Duplicate Rows | 0 |

## Class Distribution

| Code | Class Name | Samples | Percentage |
|------|-----------|---------|------------|
| N | Normal Beat | 565,723 | 82.32% |
| VEB | Ventricular Ectopic Beat | 24,660 | 3.59% |
| SVEB | Supraventricular Ectopic Beat | 13,803 | 2.01% |
| Q | Unknown / Paced Beat | 6,599 | 0.96% |
| F | Fusion Beat | 234 | 0.03% |

## Data Sources

| Source | Samples |
|--------|---------|
| Sudden Cardiac Death | 502,808 |
| MIT-BIH Supraventricular | 184,428 |

## Feature Engineering

Each sample contains 32 engineered features extracted from 2-lead ECG beats:

**Lead 0 & Lead 1 features (×2 = 32 total):**
- `pre-RR`, `post-RR`: R–R intervals before and after the beat
- `pPeak`, `tPeak`, `rPeak`, `sPeak`, `qPeak`: Wave peak amplitudes (P, T, R, S, Q)
- `qrs_interval`, `pq_interval`, `qt_interval`, `st_interval`: Interval durations
- `qrs_morph0–4`: 5 QRS morphology sample points (waveform shape descriptor)

## Notes
- MIT-BIH & Sudden Cardiac Death databases use standardized AAMI beat labels
- Dataset is heavily imbalanced (Normal dominates at ~82%)
- Class weights / SMOTE oversampling recommended during training
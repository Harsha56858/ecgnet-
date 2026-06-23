"""
Phase 2: ECG Image Generation
Converts every ECG beat sample into a waveform image for CNN image pipeline.
Also generates train/val/test splits with image_labels.csv.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import csv
from pathlib import Path
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ─── Config ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH  = PROJECT_ROOT / "dataset" / "combined_dataset.csv"
OUT_BASE   = PROJECT_ROOT / "dataset_images"
IMG_W, IMG_H = 224, 224   # Standard CNN input size
DPI = 75                  # Efficient rendering DPI
MAX_PER_CLASS = 400      # Cap for balanced dataset (saves disk + time)
RAND_SEED = 42

CLASSES = ['N', 'SVEB', 'VEB', 'F', 'Q']
LABEL_MAP = {c: i for i, c in enumerate(CLASSES)}
CLASS_COLORS = {
    'N': '#2ecc71', 'SVEB': '#3498db', 'VEB': '#e74c3c', 'F': '#f39c12', 'Q': '#9b59b6'
}

MORPH_COLS_0 = ['0_qrs_morph0','0_qrs_morph1','0_qrs_morph2','0_qrs_morph3','0_qrs_morph4']
MORPH_COLS_1 = ['1_qrs_morph0','1_qrs_morph1','1_qrs_morph2','1_qrs_morph3','1_qrs_morph4']
FEAT_COLS_0  = ['0_pre-RR','0_post-RR','0_pPeak','0_tPeak','0_rPeak','0_sPeak','0_qPeak',
                '0_qrs_interval','0_pq_interval','0_qt_interval','0_st_interval'] + MORPH_COLS_0
FEAT_COLS_1  = ['1_pre-RR','1_post-RR','1_pPeak','1_tPeak','1_rPeak','1_sPeak','1_qPeak',
                '1_qrs_interval','1_pq_interval','1_qt_interval','1_st_interval'] + MORPH_COLS_1
ALL_FEAT_COLS = FEAT_COLS_0 + FEAT_COLS_1

# ─── ECG Waveform Reconstruction ──────────────────────────────────────────────
def reconstruct_beat_waveform(row, lead_prefix='0_'):
    """
    Reconstruct approximate 1-beat ECG waveform from extracted features.
    Generates a 100-sample representation of one cardiac beat.
    """
    try:
        morph_keys = [f'{lead_prefix}qrs_morph{i}' for i in range(5)]
        morph = np.array([float(row[k]) for k in morph_keys])

        # Interval-based time markers (samples at 360 Hz)
        pre_rr = float(row.get(f'{lead_prefix}pre-RR', 100)) / 360 * 100
        post_rr = float(row.get(f'{lead_prefix}post-RR', 100)) / 360 * 100
        p_peak  = float(row.get(f'{lead_prefix}pPeak', 0))
        t_peak  = float(row.get(f'{lead_prefix}tPeak', 0))
        r_peak  = float(row.get(f'{lead_prefix}rPeak', 0))
        s_peak  = float(row.get(f'{lead_prefix}sPeak', 0))
        q_peak  = float(row.get(f'{lead_prefix}qPeak', 0))
        pq_int  = float(row.get(f'{lead_prefix}pq_interval', 3)) / 100
        qt_int  = float(row.get(f'{lead_prefix}qt_interval', 12)) / 100
        st_int  = float(row.get(f'{lead_prefix}st_interval', 5)) / 100

        # Build waveform: P wave → QRS complex → T wave
        n = 200
        t = np.linspace(0, 1, n)

        # P wave (centered at ~0.2)
        p_center = 0.2
        p_wave = p_peak * np.exp(-0.5 * ((t - p_center) / 0.06) ** 2)

        # QRS complex using morph points (centered at ~0.5)
        qrs_center = 0.5
        qrs_width = 0.12
        morph_t = np.linspace(qrs_center - qrs_width/2, qrs_center + qrs_width/2, len(morph))
        qrs_wave = np.interp(t, morph_t, morph)
        # Taper outside QRS region
        qrs_env = np.exp(-0.5 * ((t - qrs_center) / (qrs_width * 0.8)) ** 4)
        qrs_wave = qrs_wave * qrs_env

        # T wave (centered at ~0.75)
        t_center = 0.72
        t_wave = t_peak * np.exp(-0.5 * ((t - t_center) / 0.10) ** 2)

        # Combine all waves + baseline
        waveform = p_wave + qrs_wave + t_wave
        return t, waveform
    except Exception:
        return np.linspace(0, 1, 200), np.zeros(200)

# ─── Render Image ─────────────────────────────────────────────────────────────
def render_ecg_image(row, beat_class, save_path):
    """
    Render a dual-lead ECG beat as grayscale image.
    Layout: Lead 0 (top), Lead 1 (bottom).
    """
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(IMG_W/DPI, IMG_H/DPI),
                                    gridspec_kw={'hspace': 0.05})
    fig.patch.set_facecolor('white')

    for ax, prefix, lbl in [(ax0, '0_', 'L0'), (ax1, '1_', 'L1')]:
        t, wave = reconstruct_beat_waveform(row, prefix)
        ax.set_facecolor('white')
        ax.plot(t, wave, color='black', linewidth=1.2)
        ax.set_xlim(0, 1)
        ax.grid(True, color='#ffcccc', linewidth=0.5, alpha=0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.savefig(save_path, dpi=DPI, bbox_inches='tight',
                pad_inches=0, facecolor='white', format='png')
    plt.close(fig)

# ─── Build Balanced Dataset ───────────────────────────────────────────────────
def build_image_dataset(df):
    print("\nSampling balanced dataset...")

    # Drop rows with any NaN in key feature columns
    df_clean = df.dropna(subset=['type'] + MORPH_COLS_0 + MORPH_COLS_1).copy()
    df_clean = df_clean[df_clean['type'].isin(CLASSES)]

    # Balance classes
    frames = []
    for cls in CLASSES:
        sub = df_clean[df_clean['type'] == cls]
        n = min(len(sub), MAX_PER_CLASS)
        sampled = sub.sample(n=n, random_state=RAND_SEED)
        frames.append(sampled)
        print(f"  {cls}: {n:,} samples")
    balanced = pd.concat(frames, ignore_index=True)
    print(f"  Total: {len(balanced):,} samples")
    return balanced

def split_and_generate(df):
    print("\nSplitting into train/val/test (70/15/15)...")
    labels = df['type'].values

    idx = np.arange(len(df))
    train_idx, temp_idx = train_test_split(idx, test_size=0.30, stratify=labels, random_state=RAND_SEED)
    temp_labels = labels[temp_idx]
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=temp_labels, random_state=RAND_SEED)

    splits = {'train': train_idx, 'validation': val_idx, 'test': test_idx}

    all_label_rows = []
    total_rendered = 0

    for split_name, indices in splits.items():
        print(f"\n  Generating {split_name} images...")
        split_df = df.iloc[indices].reset_index(drop=True)
        split_counts = split_df['type'].value_counts().to_dict()
        print(f"    Distribution: {split_counts}")

        for i, (_, row) in enumerate(split_df.iterrows()):
            cls = row['type']
            img_name = f"sample_{total_rendered+1:06d}.png"
            save_path = OUT_BASE / split_name / cls / img_name
            render_ecg_image(row, cls, str(save_path))
            all_label_rows.append({
                'image_path': f"{split_name}/{cls}/{img_name}",
                'image_name': img_name,
                'label': LABEL_MAP[cls],
                'class': cls,
                'split': split_name,
            })
            total_rendered += 1
            if (i + 1) % 200 == 0:
                print(f"    [{split_name}] {i+1}/{len(split_df)} images rendered")

        print(f"    ✓ {len(indices)} images for {split_name}")

    # Save image_labels.csv
    label_df = pd.DataFrame(all_label_rows)
    label_df.to_csv(OUT_BASE / 'image_labels.csv', index=False)
    print(f"\n  Saved image_labels.csv → {len(label_df):,} entries")
    return label_df

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("PHASE 2: ECG IMAGE GENERATION")
    print("=" * 60)

    print("Loading combined dataset...")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    print(f"  Loaded {len(df):,} rows")

    balanced = build_image_dataset(df)
    label_df = split_and_generate(balanced)

    print("\n✓ Phase 2 Complete")
    print(f"  Images directory: {OUT_BASE}")
    print(f"  Total images generated: {len(label_df):,}")
    print(f"  Train: {(label_df['split']=='train').sum():,}")
    print(f"  Validation: {(label_df['split']=='validation').sum():,}")
    print(f"  Test: {(label_df['split']=='test').sum():,}")

if __name__ == '__main__':
    main()

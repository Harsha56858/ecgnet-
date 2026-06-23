"""
Phase 1: Complete Dataset Analysis
ECG Arrhythmia Detection System
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import json
from pathlib import Path

warnings.filterwarnings('ignore')

# ─── Configuration ────────────────────────────────────────────────────────────
# Prefer the bundled copy in dataset/raw/ (self-contained package);
# fall back to the original uploads path if running in that environment.
_BUNDLED_RAW = Path(__file__).resolve().parent / "raw"
DATA_DIR = _BUNDLED_RAW if _BUNDLED_RAW.exists() else Path("/mnt/user-data/uploads")
OUTPUT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "MIT-BIH_Supraventricular": DATA_DIR / "MIT-BIH_Supraventricular_Arrhythmia_Database.csv",
    "Sudden_Cardiac_Death": DATA_DIR / "Sudden_Cardiac_Death_Holter_Database.csv",
}

CLASS_MAP = {
    'N':    'Normal Beat',
    'SVEB': 'Supraventricular Ectopic Beat',
    'VEB':  'Ventricular Ectopic Beat',
    'F':    'Fusion Beat',
    'Q':    'Unknown / Paced Beat',
}
CLASS_COLORS = {'N': '#2ecc71', 'SVEB': '#3498db', 'VEB': '#e74c3c', 'F': '#f39c12', 'Q': '#9b59b6'}

# ─── Load & Merge ─────────────────────────────────────────────────────────────
def load_datasets():
    frames = []
    metadata = {}
    for name, path in DATASETS.items():
        if not path.exists():
            print(f"[WARN] {path} not found – skipping")
            continue
        print(f"Loading {name}...")
        df = pd.read_csv(path, low_memory=False)
        df['source'] = name
        frames.append(df)
        metadata[name] = {
            'rows': len(df),
            'columns': len(df.columns),
            'classes': df['type'].value_counts().to_dict(),
            'missing': int(df.isnull().sum().sum()),
        }
        print(f"  → {len(df):,} rows, {len(df.columns)} columns")
    combined = pd.concat(frames, ignore_index=True)
    return combined, metadata

# ─── Analysis ─────────────────────────────────────────────────────────────────
def analyze(df):
    report = {}

    # Basic stats
    report['total_samples'] = len(df)
    report['total_features'] = len(df.columns) - 2  # exclude record & type
    report['num_classes'] = df['type'].dropna().nunique()
    report['class_distribution'] = df['type'].value_counts().to_dict()
    report['class_names'] = {k: CLASS_MAP.get(k, k) for k in df['type'].dropna().unique()}
    report['missing_values'] = int(df.isnull().sum().sum())
    report['missing_pct'] = round(df.isnull().sum().sum() / df.size * 100, 3)
    report['duplicate_rows'] = int(df.duplicated().sum())
    report['sources'] = df['source'].value_counts().to_dict()

    # Feature columns (numeric signal features)
    feature_cols = [c for c in df.columns if c not in ('record', 'type', 'source')]
    feat_df = df[feature_cols].apply(pd.to_numeric, errors='coerce')
    report['feature_stats'] = feat_df.describe().round(4).to_dict()
    report['num_feature_columns'] = len(feature_cols)
    report['signal_leads'] = 2  # 0_ and 1_ prefixed features (2-lead ECG)

    return report

# ─── Plots ────────────────────────────────────────────────────────────────────
def plot_class_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#0d1117')
    for ax in axes:
        ax.set_facecolor('#0d1117')
        ax.tick_params(colors='white')
        ax.spines[:].set_color('#30363d')

    counts = df['type'].value_counts()
    colors = [CLASS_COLORS.get(k, '#888') for k in counts.index]

    # Bar chart
    bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor='#30363d', linewidth=1.5)
    axes[0].set_title('Class Distribution (Sample Count)', color='white', fontsize=14, pad=12)
    axes[0].set_xlabel('Beat Class', color='#8b949e')
    axes[0].set_ylabel('Number of Samples', color='#8b949e')
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
                     f'{val:,}', ha='center', va='bottom', color='white', fontsize=10, fontweight='bold')
    axes[0].set_xticks(range(len(counts)))
    axes[0].set_xticklabels([f"{k}\n{CLASS_MAP.get(k,k)}" for k in counts.index], color='#8b949e', fontsize=9)
    axes[0].yaxis.set_tick_params(labelcolor='#8b949e')

    # Pie chart
    wedge_props = {'linewidth': 2, 'edgecolor': '#0d1117'}
    axes[1].pie(counts.values, labels=[f"{k} ({v:,})" for k, v in zip(counts.index, counts.values)],
                colors=colors, autopct='%1.1f%%', startangle=90,
                wedgeprops=wedge_props, textprops={'color': 'white', 'fontsize': 10})
    axes[1].set_title('Class Distribution (Percentage)', color='white', fontsize=14, pad=12)

    plt.suptitle('ECG Arrhythmia Dataset — Class Distribution', color='white', fontsize=16, y=1.01)
    plt.tight_layout()
    out = PLOTS_DIR / 'class_distribution.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  Saved: {out}")

def plot_sample_ecg_waveforms(df):
    """
    The dataset contains extracted beat FEATURES (RR intervals, peak amplitudes, etc.)
    from 2-lead ECG. We reconstruct a representative QRS morphology from morph samples.
    """
    classes = df['type'].dropna().unique()
    fig, axes = plt.subplots(len(classes), 2, figsize=(18, 4 * len(classes)))
    fig.patch.set_facecolor('#0d1117')
    fig.suptitle('Sample ECG Beat Morphology per Class (2 Leads)', color='white', fontsize=16, y=1.01)

    morph_cols_0 = ['0_qrs_morph0','0_qrs_morph1','0_qrs_morph2','0_qrs_morph3','0_qrs_morph4']
    morph_cols_1 = ['1_qrs_morph0','1_qrs_morph1','1_qrs_morph2','1_qrs_morph3','1_qrs_morph4']

    for i, cls in enumerate(sorted(classes)):
        subset = df[df['type'] == cls].dropna(subset=morph_cols_0 + morph_cols_1)
        if len(subset) == 0:
            continue
        sample = subset.iloc[0]
        color = CLASS_COLORS.get(cls, '#888')

        for j, (morph_cols, lead_name) in enumerate([(morph_cols_0, 'Lead 0'), (morph_cols_1, 'Lead 1')]):
            ax = axes[i][j]
            ax.set_facecolor('#0d1117')
            ax.spines[:].set_color('#30363d')

            morph = [float(sample[c]) for c in morph_cols]
            # Build extended waveform: flat → morph → flat
            x_full = np.linspace(0, 1, 100)
            wave_x = np.linspace(0.25, 0.75, len(morph))
            y_full = np.interp(x_full, wave_x, morph)

            ax.plot(x_full, y_full, color=color, linewidth=2.5)
            ax.fill_between(x_full, y_full, alpha=0.15, color=color)
            ax.axhline(0, color='#30363d', linewidth=0.8, linestyle='--')

            pre_rr  = float(sample.get('0_pre-RR', 0))
            post_rr = float(sample.get('0_post-RR', 0))
            r_peak  = float(sample.get('0_rPeak', 0))

            ax.set_title(f'{cls} — {CLASS_MAP.get(cls, cls)} | {lead_name}',
                         color='white', fontsize=11)
            ax.set_ylabel('Amplitude (mV)', color='#8b949e', fontsize=9)
            ax.set_xlabel('Normalized Time', color='#8b949e', fontsize=9)
            ax.tick_params(colors='#8b949e')
            info = f'R-Peak: {r_peak:.3f}  Pre-RR: {pre_rr:.0f}  Post-RR: {post_rr:.0f}'
            ax.text(0.02, 0.95, info, transform=ax.transAxes,
                    color='#8b949e', fontsize=8, verticalalignment='top')

    plt.tight_layout()
    out = PLOTS_DIR / 'sample_ecg_waveforms.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  Saved: {out}")

def plot_feature_correlation(df):
    feature_cols = [c for c in df.columns if c.startswith(('0_', '1_'))]
    feat_df = df[feature_cols[:16]].apply(pd.to_numeric, errors='coerce').dropna()

    fig, ax = plt.subplots(figsize=(14, 12))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')

    corr = feat_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax,
                annot=True, fmt='.2f', annot_kws={'size': 7, 'color': 'white'},
                cbar_kws={'shrink': 0.8})

    ax.set_title('Feature Correlation Matrix (Lead 0 + Lead 1)', color='white', fontsize=14, pad=12)
    ax.tick_params(colors='white', labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', color='white')
    plt.setp(ax.get_yticklabels(), rotation=0, color='white')

    plt.tight_layout()
    out = PLOTS_DIR / 'feature_correlation.png'
    plt.savefig(out, dpi=120, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  Saved: {out}")

def plot_rr_distributions(df):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor('#0d1117')
    fig.suptitle('RR Interval & R-Peak Distributions by Class', color='white', fontsize=15)

    features = ['0_pre-RR', '0_post-RR', '0_rPeak', '0_qrs_interval']
    titles   = ['Pre-RR Interval (Lead 0)', 'Post-RR Interval (Lead 0)',
                 'R-Peak Amplitude (Lead 0)', 'QRS Interval (Lead 0)']

    classes = sorted(df['type'].dropna().unique())
    for ax, feat, title in zip(axes.flatten(), features, titles):
        ax.set_facecolor('#0d1117')
        ax.spines[:].set_color('#30363d')
        ax.tick_params(colors='#8b949e')
        ax.set_title(title, color='white', fontsize=11)
        ax.set_xlabel(feat, color='#8b949e', fontsize=9)
        ax.set_ylabel('Density', color='#8b949e', fontsize=9)

        for cls in classes:
            vals = pd.to_numeric(df.loc[df['type'] == cls, feat], errors='coerce').dropna()
            if len(vals) < 10:
                continue
            # Clip outliers for clean plot
            low, high = vals.quantile(0.01), vals.quantile(0.99)
            vals = vals.clip(low, high)
            vals.plot.kde(ax=ax, label=f"{cls}", color=CLASS_COLORS.get(cls, '#888'),
                          linewidth=2, alpha=0.85)
        ax.legend(fontsize=9, facecolor='#161b22', labelcolor='white', framealpha=0.8)

    plt.tight_layout()
    out = PLOTS_DIR / 'rr_distributions.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  Saved: {out}")

def plot_source_comparison(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#0d1117')
    fig.suptitle('Dataset Source Comparison', color='white', fontsize=15)

    sources = df['source'].unique()
    colors_src = ['#3498db', '#e74c3c']

    for i, ax in enumerate(axes):
        ax.set_facecolor('#0d1117')
        ax.spines[:].set_color('#30363d')
        ax.tick_params(colors='#8b949e')

    # Per-source class counts
    for i, src in enumerate(sources):
        sub = df[df['source'] == src]['type'].value_counts()
        x = np.arange(len(sub))
        offset = (i - len(sources)/2 + 0.5) * 0.35
        axes[0].bar(x + offset, sub.values, width=0.35,
                    color=colors_src[i % 2], label=src.replace('_', ' '), alpha=0.85, edgecolor='#0d1117')

    axes[0].set_xticks(range(5))
    axes[0].set_xticklabels(['N', 'SVEB', 'VEB', 'F', 'Q'], color='#8b949e')
    axes[0].set_title('Class Count per Source', color='white', fontsize=12)
    axes[0].set_ylabel('Count', color='#8b949e')
    axes[0].legend(facecolor='#161b22', labelcolor='white', fontsize=9)

    # Stacked percent
    source_totals = df.groupby(['source', 'type']).size().unstack(fill_value=0)
    source_totals_pct = source_totals.div(source_totals.sum(axis=1), axis=0) * 100
    bottom = np.zeros(len(source_totals_pct))
    cls_order = ['N', 'SVEB', 'VEB', 'F', 'Q']
    for cls in cls_order:
        if cls in source_totals_pct.columns:
            axes[1].bar(range(len(source_totals_pct)), source_totals_pct[cls],
                        bottom=bottom, label=cls, color=CLASS_COLORS.get(cls, '#888'), edgecolor='#0d1117')
            bottom += source_totals_pct[cls].values
    axes[1].set_xticks(range(len(source_totals_pct)))
    axes[1].set_xticklabels([s.replace('_', '\n') for s in source_totals_pct.index],
                             color='#8b949e', fontsize=9)
    axes[1].set_title('Class Composition (%) per Source', color='white', fontsize=12)
    axes[1].set_ylabel('Percentage (%)', color='#8b949e')
    axes[1].legend(facecolor='#161b22', labelcolor='white', fontsize=9, loc='lower right')
    axes[1].yaxis.set_tick_params(labelcolor='#8b949e')

    plt.tight_layout()
    out = PLOTS_DIR / 'source_comparison.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  Saved: {out}")

# ─── Save Report ──────────────────────────────────────────────────────────────
def save_report(report):
    # JSON
    with open(OUTPUT_DIR / 'dataset_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)

    # Markdown summary
    lines = [
        "# ECG Arrhythmia Dataset — Analysis Report",
        "",
        "## Dataset Overview",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total Samples | {report['total_samples']:,} |",
        f"| Number of Features | {report['num_feature_columns']} (32 engineered features, 2 leads) |",
        f"| Number of Classes | {report['num_classes']} |",
        f"| ECG Leads | {report['signal_leads']} |",
        f"| Missing Values | {report['missing_values']:,} ({report['missing_pct']}%) |",
        f"| Duplicate Rows | {report['duplicate_rows']:,} |",
        "",
        "## Class Distribution",
        "",
        "| Code | Class Name | Samples | Percentage |",
        "|------|-----------|---------|------------|",
    ]
    total = report['total_samples']
    for code, count in sorted(report['class_distribution'].items(), key=lambda x: -x[1]):
        if isinstance(count, int):
            pct = count / total * 100
            name = CLASS_MAP.get(code, code)
            lines.append(f"| {code} | {name} | {count:,} | {pct:.2f}% |")

    lines += [
        "",
        "## Data Sources",
        "",
        "| Source | Samples |",
        "|--------|---------|",
    ]
    for src, cnt in report['sources'].items():
        lines.append(f"| {src.replace('_', ' ')} | {cnt:,} |")

    lines += [
        "",
        "## Feature Engineering",
        "",
        "Each sample contains 32 engineered features extracted from 2-lead ECG beats:",
        "",
        "**Lead 0 & Lead 1 features (×2 = 32 total):**",
        "- `pre-RR`, `post-RR`: R–R intervals before and after the beat",
        "- `pPeak`, `tPeak`, `rPeak`, `sPeak`, `qPeak`: Wave peak amplitudes (P, T, R, S, Q)",
        "- `qrs_interval`, `pq_interval`, `qt_interval`, `st_interval`: Interval durations",
        "- `qrs_morph0–4`: 5 QRS morphology sample points (waveform shape descriptor)",
        "",
        "## Notes",
        "- MIT-BIH & Sudden Cardiac Death databases use standardized AAMI beat labels",
        "- Dataset is heavily imbalanced (Normal dominates at ~82%)",
        "- Class weights / SMOTE oversampling recommended during training",
    ]

    with open(OUTPUT_DIR / 'dataset_report.md', 'w') as f:
        f.write('\n'.join(lines))

    print(f"  Reports saved to {OUTPUT_DIR}")

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("PHASE 1: DATASET ANALYSIS")
    print("=" * 60)

    df, meta = load_datasets()

    print("\nRunning analysis...")
    report = analyze(df)
    report['per_dataset_metadata'] = meta

    print("\nGenerating plots...")
    plot_class_distribution(df)
    plot_sample_ecg_waveforms(df)
    plot_feature_correlation(df)
    plot_rr_distributions(df)
    plot_source_comparison(df)

    print("\nSaving reports...")
    save_report(report)

    # Save combined dataset
    combined_path = OUTPUT_DIR / 'combined_dataset.csv'
    df.to_csv(combined_path, index=False)
    print(f"  Combined dataset saved: {combined_path}")

    print("\n✓ Phase 1 Complete")
    print(f"  Total samples: {report['total_samples']:,}")
    print(f"  Classes: {list(report['class_distribution'].keys())}")
    print(f"  Missing values: {report['missing_values']:,} ({report['missing_pct']}%)")

if __name__ == '__main__':
    main()

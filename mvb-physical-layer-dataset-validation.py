"""
MVB Physical-Layer Dataset — Technical Validation Script
========================================================
This script performs statistical validation and frequency-domain analysis
on the MVB physical-layer dataset.

Output (saved to OUTPUT_DIR):
    - verification_per_file.csv       : Per-file voltage statistics
    - verification_category_stability.csv : Per-category repeatability statistics
    - spectral_features.csv           : Spectral features for each fault type
    - waveform_*.pdf                  : Time-domain waveform plots (one per category)
    - spectra_all.pdf                 : Combined PSD plot (all categories)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION — modify these paths as needed
# ============================================================
DATA_DIR = Path(r"")                          # Raw data directory
OUTPUT_DIR = Path(r"")   # Output directory (CHANGED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sampling parameters
FS = 125e6          # 125 MHz
DT_NS = 8.0         # 8 ns sampling interval
NPERSEG = 4096      # Welch window length
NOVERLAP = 2048     # Overlap points (50%)

# Active region detection
WINDOW_SIZE = 5000
STEP = 2500
PLOT_POINTS = 5000  # Points to plot per waveform

# Fault categories (must match folder names)
CATEGORIES = [
    "Normal", "Near-end", "Far-end", "Double-end",
    "Ground-Single", "Ground-Double",
    "Open-circuit_Single", "Open-circuit_Double"
]


# ============================================================
# HELPER CLASSES & FUNCTIONS
# ============================================================

class RunningStats:
    """Compute mean, std, min, max in a single pass (Welford's method)."""
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0
        self.min_val = float('inf')
        self.max_val = -float('inf')

    def update(self, arr):
        for val in arr:
            self.n += 1
            delta = val - self.mean
            self.mean += delta / self.n
            delta2 = val - self.mean
            self.M2 += delta * delta2
            if val < self.min_val:
                self.min_val = val
            if val > self.max_val:
                self.max_val = val

    def std(self):
        if self.n < 2:
            return 0.0
        return np.sqrt(self.M2 / (self.n - 1))


def find_active_region(voltages, window_size=WINDOW_SIZE, step=STEP):
    """
    Find the region of highest signal activity using sliding-window variance.
    Returns (start_index, end_index).
    """
    if len(voltages) <= window_size:
        return 0, len(voltages)
    variances = []
    for start in range(0, len(voltages) - window_size, step):
        window = voltages[start:start + window_size]
        variances.append(np.var(window))
    if not variances:
        return 0, window_size
    best_start = np.argmax(variances) * step
    return best_start, best_start + window_size


def get_category_from_path(filepath):
    """Category is the parent folder name."""
    return filepath.parent.name


def analyze_file_time(filepath):
    """
    Compute per-file voltage statistics and locate active region.
    Returns a dict with statistics and plot data, or None on error.
    """
    try:
        df = pd.read_csv(filepath, usecols=['AnalogChnB'], engine='python')
        volt = df['AnalogChnB'].values
        n_rows = len(volt)

        stats = RunningStats()
        stats.update(volt)

        active_start, active_end = find_active_region(volt)
        plot_n = min(PLOT_POINTS, active_end - active_start)
        v_plot = volt[active_start:active_start + plot_n]
        t_plot_sec = (np.arange(plot_n) * DT_NS) * 1e-9  # time axis in seconds

        return {
            'filepath': str(filepath.relative_to(DATA_DIR)),
            'n_rows': n_rows,
            'dt_ns': DT_NS,
            'v_mean': stats.mean,
            'v_std': stats.std(),
            'v_min': stats.min_val,
            'v_max': stats.max_val,
            'v_plot': v_plot,
            't_plot_sec': t_plot_sec,
            'active_start_us': active_start * DT_NS / 1000,
            'active_end_us': active_end * DT_NS / 1000,
        }
    except Exception as e:
        print(f"  ERROR processing {filepath}: {e}")
        return None


def get_first_file(category):
    """
    Return the first matching CSV file for a category.
    Priority: *_0.csv or *_B+0.csv, then fallback to any *.csv.
    """
    cat_dir = DATA_DIR / category
    if not cat_dir.exists():
        print(f"  WARNING: Directory not found {cat_dir}")
        return None
    candidates = list(cat_dir.glob("*0.csv"))
    if not candidates:
        candidates = list(cat_dir.glob("*.csv"))
    if candidates:
        chosen = candidates[0]
        print(f"  [{category}] Using file: {chosen.name}")
        return chosen
    return None


# ============================================================
# PART 1: TIME-DOMAIN STATISTICAL VALIDATION (ALL 100 FILES)
# ============================================================
print("=" * 60)
print("PART 1: Time-Domain Statistical Validation")
print("=" * 60)

csv_files = list(DATA_DIR.rglob("*.csv"))
print(f"Found {len(csv_files)} CSV files\n")

if not csv_files:
    print("No CSV files found. Check DATA_DIR path.")
    exit()

all_files_data = []
category_files = {}

for csv_file in csv_files:
    cat = get_category_from_path(csv_file)
    print(f"Processing: {csv_file.relative_to(DATA_DIR)}")
    res = analyze_file_time(csv_file)
    if res is None:
        continue

    all_files_data.append({
        'filepath': res['filepath'],
        'category': cat,
        'rows': res['n_rows'],
        'dt_ns': res['dt_ns'],
        'voltage_mean_V': res['v_mean'],
        'voltage_std_V': res['v_std'],
        'voltage_min_V': res['v_min'],
        'voltage_max_V': res['v_max'],
    })

    if cat not in category_files:
        category_files[cat] = []
    category_files[cat].append(res)

# ---- Save per-file summary ----
df_files = pd.DataFrame(all_files_data)
per_file_csv = OUTPUT_DIR / "verification_per_file.csv"
df_files.to_csv(per_file_csv, index=False)
print(f"\nSaved per-file summary: {per_file_csv}")

# ---- Compute per-category repeatability statistics ----
summary_categories = []
for cat, res_list in category_files.items():
    n_files = len(res_list)
    means = [r['v_mean'] for r in res_list]
    stds = [r['v_std'] for r in res_list]
    mins = [r['v_min'] for r in res_list]
    maxs = [r['v_max'] for r in res_list]

    summary_categories.append({
        'category': cat,
        'num_files': n_files,
        'mean_of_means': np.mean(means),
        'std_of_means': np.std(means),
        'mean_of_stds': np.mean(stds),
        'std_of_stds': np.std(stds),
        'mean_of_mins': np.mean(mins),
        'std_of_mins': np.std(mins),
        'mean_of_maxs': np.mean(maxs),
        'std_of_maxs': np.std(maxs),
    })

df_cat = pd.DataFrame(summary_categories)
cat_csv = OUTPUT_DIR / "verification_category_stability.csv"
df_cat.to_csv(cat_csv, index=False)
print(f"Saved category stability: {cat_csv}")

# ---- Plot waveform for each category (first file) ----
print("\nGenerating waveform plots...")
for cat, res_list in category_files.items():
    first_res = res_list[0]
    t = first_res['t_plot_sec']
    v = first_res['v_plot']
    if len(t) == 0:
        print(f"  WARNING: {cat} has no valid plot data, skipping")
        continue

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, v, linewidth=0.5, color='b')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Voltage (V)')
    ax.set_title(f'MVB Raw Voltage Waveform — {cat}')
    ax.grid(True, linestyle='--', alpha=0.6)

    fname = Path(first_res['filepath']).name
    info = (
        f"File: {fname}\n"
        f"Rows: {first_res['n_rows']} | dt: {first_res['dt_ns']:.2f} ns\n"
        f"Mean: {first_res['v_mean']:.3f} V | Std: {first_res['v_std']:.3f} V\n"
        f"Min: {first_res['v_min']:.3f} V | Max: {first_res['v_max']:.3f} V\n"
        f"Active region: {first_res['active_start_us']:.1f}–{first_res['active_end_us']:.1f} µs"
    )
    ax.text(0.02, 0.95, info, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))

    plt.tight_layout()
    pdf_path = OUTPUT_DIR / f"waveform_{cat}.pdf"
    plt.savefig(pdf_path, format='pdf')
    plt.close()
    print(f"  Saved: {pdf_path}")

print("\nTime-domain validation complete.\n")


# ============================================================
# PART 2: FREQUENCY-DOMAIN ANALYSIS (ONE REPRESENTATIVE PER CATEGORY)
# ============================================================
print("=" * 60)
print("PART 2: Frequency-Domain Analysis")
print("=" * 60)

spectral_features = []
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
axes = axes.flatten()

for idx, cat in enumerate(CATEGORIES):
    filepath = get_first_file(cat)
    if filepath is None:
        print(f"  Skipping {cat}: no file found")
        axes[idx].set_visible(False)
        continue

    print(f"  Processing: {filepath.relative_to(DATA_DIR)}")

    try:
        df = pd.read_csv(filepath, usecols=['AnalogChnB'], engine='python')
        voltage = df['AnalogChnB'].values
    except Exception as e:
        print(f"  ERROR reading {filepath}: {e}")
        axes[idx].set_visible(False)
        continue

    # Compute PSD using Welch's method
    f, Pxx = signal.welch(voltage, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP)
    Pxx_db = 10 * np.log10(Pxx + 1e-12)
    Pxx_norm = Pxx_db - np.max(Pxx_db)

    # Extract spectral features
    total_power = np.sum(Pxx)
    if total_power > 0:
        centroid = np.sum(f * Pxx) / total_power
        peak_idx = np.argmax(Pxx)
        peak_freq = f[peak_idx]
        half_power = np.max(Pxx) / 2
        indices = np.where(Pxx >= half_power)[0]
        bandwidth = f[indices[-1]] - f[indices[0]] if len(indices) > 0 else 0
    else:
        centroid = peak_freq = bandwidth = 0

    spectral_features.append({
        'category': cat,
        'centroid_freq_MHz': centroid / 1e6,
        'peak_freq_MHz': peak_freq / 1e6,
        'bandwidth_MHz': bandwidth / 1e6,
        'total_power_dB': 10 * np.log10(total_power + 1e-12),
    })

    # Plot
    ax = axes[idx]
    ax.plot(f / 1e6, Pxx_norm, linewidth=0.8)
    ax.set_xlim(0, 20)
    ax.set_ylim(-60, 0)
    ax.set_title(cat, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Frequency (MHz)')
    if idx % 4 == 0:
        ax.set_ylabel('Norm. Power (dB)')

# Hide unused subplots
for j in range(len(CATEGORIES), 8):
    axes[j].set_visible(False)

plt.tight_layout()
spectrum_pdf = OUTPUT_DIR / "spectra_all.pdf"
plt.savefig(spectrum_pdf, dpi=300)
plt.close()
print(f"\nSaved combined PSD plot: {spectrum_pdf}")

# Save spectral features table
df_features = pd.DataFrame(spectral_features)
feature_csv = OUTPUT_DIR / "spectral_features.csv"
df_features.to_csv(feature_csv, index=False)
print(f"Saved spectral features: {feature_csv}")

print("\n" + "=" * 60)
print("ALL DONE!")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 60)
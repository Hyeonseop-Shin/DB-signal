"""V1: Transaction Time Series Periodicity Discovery.

Verify that DB transaction time series exhibit discoverable periodic patterns.
Gate experiment: must pass before proceeding to V2+.
"""
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.fft import rfft, rfftfreq
from pathlib import Path

import common

OUT_DIR = common.RESULTS_DIR / 'V1_periodicity'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS_NORMAL = [
    'QUERY__slow', 'QUERY__general',
    'CONNECT', 'CONNECT_FAILED', 'QUIT', 'SERVER_WARNING',
]


def fisher_g_test(periodogram: np.ndarray) -> tuple[float, float]:
    """Fisher's exact test for periodicity. Returns (g_statistic, p_value)."""
    from math import comb
    g = periodogram.max() / periodogram.sum()
    n = len(periodogram)
    # Exact inclusion-exclusion formula
    p_value = sum(
        (-1) ** (k + 1) * comb(n, k) * max(0.0, 1.0 - k * g) ** (n - 1)
        for k in range(1, int(1.0 / g) + 1)
    )
    return float(g), float(max(min(p_value, 1.0), 0.0))


def analyze_channel(x: np.ndarray, bin_sec: int, channel_name: str) -> dict:
    """Run FFT + Welch + Fisher g-test on one channel."""
    N = len(x)
    if N < 8 or np.std(x) == 0:
        return {
            'channel': channel_name,
            'n_bins': N,
            'has_periodicity': False,
            'reason': 'insufficient data or zero variance',
        }

    # --- Raw FFT ---
    X = rfft(x - x.mean())  # remove DC
    freqs = rfftfreq(N, d=bin_sec)
    power = np.abs(X) ** 2
    periods_min = np.where(freqs > 0, 1.0 / (freqs * 60), np.inf)

    # Exclude DC (index 0)
    periodogram = power[1:]
    freqs_no_dc = freqs[1:]
    periods_no_dc = periods_min[1:]

    # Top-5 dominant peaks
    if len(periodogram) < 5:
        top_k = len(periodogram)
    else:
        top_k = 5
    peak_idx = np.argsort(periodogram)[-top_k:][::-1]
    dominant_periods = periods_no_dc[peak_idx]
    dominant_powers = periodogram[peak_idx]
    dominant_freqs_hz = freqs_no_dc[peak_idx]

    # Fisher g-test
    g_stat, p_value = fisher_g_test(periodogram)

    # Power concentration: top-5 peaks share of total power
    top5_power_share = dominant_powers.sum() / (periodogram.sum() + 1e-10)

    # Check if any dominant period falls in 5-60 min range
    in_range = [(5 <= p <= 60) for p in dominant_periods]
    has_period_in_range = any(in_range)

    # --- Welch PSD ---
    nperseg = min(256, N // 4)
    if nperseg < 16:
        nperseg = min(16, N)
    f_welch, psd_welch = welch(x, fs=1.0 / bin_sec, nperseg=nperseg,
                               noverlap=nperseg // 2, detrend='linear')

    return {
        'channel': channel_name,
        'n_bins': N,
        'bin_sec': bin_sec,
        'dominant_periods_min': dominant_periods.tolist(),
        'dominant_powers': dominant_powers.tolist(),
        'dominant_freqs_hz': dominant_freqs_hz.tolist(),
        'fisher_g': g_stat,
        'fisher_p_value': p_value,
        'top5_power_share': float(top5_power_share),
        'has_period_in_5_60min': has_period_in_range,
        'has_periodicity': p_value < 0.01,
        'total_power': float(periodogram.sum()),
        # Store for plotting
        '_freqs': freqs_no_dc,
        '_periodogram': periodogram,
        '_f_welch': f_welch,
        '_psd_welch': psd_welch,
    }


def plot_fft_power_spectra(results_by_channel: dict, bin_sec: int, filename: str):
    """2x3 grid of FFT power spectra per channel."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f'FFT Power Spectra (bin={bin_sec}s)', fontsize=14)

    for idx, ch in enumerate(CHANNELS_NORMAL):
        ax = axes[idx // 3, idx % 3]
        r = results_by_channel.get(ch)
        if r is None or '_freqs' not in r:
            ax.set_title(f'{ch}\n(no data)')
            continue

        freqs = r['_freqs']
        power = r['_periodogram']
        periods = np.where(freqs > 0, 1.0 / (freqs * 60), np.inf)

        # Plot in period space (minutes), log scale
        valid = periods < 600  # cap at 10 hours
        ax.semilogy(periods[valid], power[valid], linewidth=0.8)
        ax.set_xlabel('Period (min)')
        ax.set_ylabel('Power')
        ax.set_title(
            f'{ch}\nFisher p={r["fisher_p_value"]:.2e}, '
            f'top5={r["top5_power_share"]:.1%}'
        )
        ax.axvspan(5, 60, alpha=0.1, color='green', label='5-60 min')

        # Mark dominant peaks
        for p, pw in zip(r['dominant_periods_min'][:3], r['dominant_powers'][:3]):
            if 0 < p < 600:
                ax.axvline(p, color='red', alpha=0.5, linestyle='--', linewidth=0.7)
                ax.annotate(f'{p:.1f}m', (p, pw), fontsize=7, color='red')

        ax.set_xlim(0, 300)

    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUT_DIR / filename}")


def plot_welch_psd(results_by_channel: dict, bin_sec: int, filename: str):
    """Welch PSD for QUERY_slow and QUERY_general."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Welch PSD (bin={bin_sec}s)', fontsize=14)

    for idx, ch in enumerate(['QUERY__slow', 'QUERY__general']):
        ax = axes[idx]
        r = results_by_channel.get(ch)
        if r is None or '_f_welch' not in r:
            ax.set_title(f'{ch} (no data)')
            continue

        f_welch = r['_f_welch']
        psd = r['_psd_welch']
        periods = np.where(f_welch > 0, 1.0 / (f_welch * 60), np.inf)

        valid = (periods > 0) & (periods < 600)
        ax.semilogy(periods[valid], psd[valid], linewidth=1.0)
        ax.set_xlabel('Period (min)')
        ax.set_ylabel('PSD')
        ax.set_title(ch)
        ax.axvspan(5, 60, alpha=0.1, color='green')
        ax.set_xlim(0, 300)

    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {OUT_DIR / filename}")


def run_v1():
    print("Loading normal_only data...")
    df = common.load_normal_only()
    print(f"  Loaded {len(df)} events")

    all_results = {}

    for bin_sec, bin_str in [(60, '60s'), (30, '30s')]:
        print(f"\n=== Bin size: {bin_str} ===")
        ts = common.build_channel_timeseries(
            df, bin_size=bin_str, split_query_by_source=True,
            channels=CHANNELS_NORMAL,
        )
        print(f"  Time series shape: {ts.shape}, columns: {list(ts.columns)}")

        results = {}
        for ch in ts.columns:
            x = ts[ch].values.astype(float)
            r = analyze_channel(x, bin_sec, ch)
            results[ch] = r
            print(f"  {ch}: N={r['n_bins']}, periodicity={r.get('has_periodicity', False)}, "
                  f"Fisher p={r.get('fisher_p_value', 'N/A')}")
            if 'dominant_periods_min' in r:
                print(f"    Top periods (min): {[f'{p:.1f}' for p in r['dominant_periods_min'][:3]]}")

        # Plots
        plot_fft_power_spectra(results, bin_sec, f'fft_power_spectra_{bin_str}.png')
        plot_welch_psd(results, bin_sec, f'periodogram_by_event_type_{bin_str}.png')

        all_results[bin_str] = results

    # --- Gate check ---
    print("\n=== GATE CHECK ===")
    gate_pass = False
    partial_pass = False

    for bin_str in ['60s', '30s']:
        for ch in ['QUERY__slow', 'QUERY__general']:
            r = all_results[bin_str].get(ch, {})
            if r.get('has_periodicity', False) and r.get('has_period_in_5_60min', False):
                print(f"  PASS: {ch} @ {bin_str} has significant periodicity (p={r['fisher_p_value']:.2e})")
                if bin_str == '60s':
                    gate_pass = True
                else:
                    partial_pass = True

    for bin_str in ['60s', '30s']:
        for ch in ['QUERY__slow', 'QUERY__general']:
            r = all_results[bin_str].get(ch, {})
            if r.get('top5_power_share', 0) > 0.15:
                print(f"  Power concentration: {ch} @ {bin_str} top5={r['top5_power_share']:.1%} > 15%")

    if gate_pass:
        verdict = 'PASS'
    elif partial_pass:
        verdict = 'PARTIAL_PASS'
    else:
        # Check if any channel at any bin size shows periodicity
        any_periodic = any(
            all_results[b].get(c, {}).get('has_periodicity', False)
            for b in ['60s', '30s']
            for c in CHANNELS_NORMAL
        )
        if any_periodic:
            verdict = 'PARTIAL_PASS'
        else:
            verdict = 'FAIL'

    print(f"\n  V1 VERDICT: {verdict}")

    # --- Save report ---
    # Strip non-serializable plotting data
    clean_results = {}
    for bin_str, res in all_results.items():
        clean_results[bin_str] = {}
        for ch, r in res.items():
            clean_results[bin_str][ch] = {
                k: v for k, v in r.items() if not k.startswith('_')
            }

    report = {
        'experiment': 'V1_periodicity',
        'verdict': verdict,
        'gate_pass': gate_pass,
        'partial_pass': partial_pass,
        'description': 'Transaction time series periodicity discovery',
        'pass_criteria': 'QUERY__slow or QUERY__general shows Fisher p<0.01 + period in 5-60min at 60s bins',
        'results': clean_results,
    }
    common.save_report(report, OUT_DIR / 'v1_report.json')

    # Save dominant frequencies separately
    dominant = {}
    for bin_str, res in clean_results.items():
        dominant[bin_str] = {}
        for ch, r in res.items():
            dominant[bin_str][ch] = {
                'dominant_periods_min': r.get('dominant_periods_min', []),
                'fisher_g': r.get('fisher_g'),
                'fisher_p_value': r.get('fisher_p_value'),
                'has_periodicity': r.get('has_periodicity', False),
            }
    common.save_report(dominant, OUT_DIR / 'dominant_frequencies.json')

    return verdict


if __name__ == '__main__':
    verdict = run_v1()
    sys.exit(0 if verdict != 'FAIL' else 1)

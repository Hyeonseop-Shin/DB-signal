"""V8: Graph Spectral Approach — co-occurrence graph Laplacian eigenvalue analysis."""
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from scipy.stats import mannwhitneyu

warnings.filterwarnings('ignore')

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

OUT_DIR = Path('/workspace/dbsignal/results/V8_graph_spectral')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Parameters ──────────────────────────────────────────────────────────────
COOCCURRENCE_WINDOW = '5min'
SNAPSHOT_WINDOW = '30min'
ATTACK_FRACTION_THRESHOLD = 0.5


# ── Graph construction ───────────────────────────────────────────────────────

def build_cooccurrence_graph(df: pd.DataFrame, time_window: str = '5min',
                              node_col: str = 'event_type'):
    """Build co-occurrence adjacency matrix from events within time windows."""
    df = df.copy()
    df['window'] = df['timestamp'].dt.floor(time_window)
    nodes = sorted(df[node_col].dropna().unique())
    node_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    adj = np.zeros((n, n))
    for _, group in df.groupby('window'):
        present = group[node_col].dropna().unique()
        indices = [node_idx[p] for p in present if p in node_idx]
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                adj[indices[i], indices[j]] += 1
                adj[indices[j], indices[i]] += 1
    return adj, nodes


def compute_spectral_features(adj: np.ndarray) -> dict:
    """Compute Graph Laplacian spectral features."""
    deg = adj.sum(axis=1)
    deg_safe = np.where(deg > 0, deg, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(deg_safe)
    adj_norm = adj * np.outer(d_inv_sqrt, d_inv_sqrt)
    L = np.eye(len(adj)) - adj_norm
    eigenvalues = np.sort(np.linalg.eigvalsh(L))
    spectral_gap = float(eigenvalues[1] - eigenvalues[0]) if len(eigenvalues) > 1 else 0.0
    return {
        'eigenvalues': eigenvalues.tolist(),
        'spectral_gap': spectral_gap,
        'algebraic_connectivity': float(eigenvalues[1]) if len(eigenvalues) > 1 else 0.0,
        'largest_eigenvalue': float(eigenvalues[-1]),
        'num_zero_eigenvalues': int(np.sum(np.abs(eigenvalues) < 1e-10)),
    }


def spectral_gap_timeline(df: pd.DataFrame, snapshot_window: str = '30min',
                           cooccurrence_window: str = '5min',
                           node_col: str = 'event_type') -> pd.DataFrame:
    """Compute spectral features per time snapshot."""
    snapshots = []
    for snapshot_start, group in df.groupby(pd.Grouper(key='timestamp', freq=snapshot_window)):
        if len(group) < 10:
            continue
        adj, nodes = build_cooccurrence_graph(group, cooccurrence_window, node_col)
        features = compute_spectral_features(adj)
        features['timestamp'] = snapshot_start
        features['n_events'] = len(group)
        features['attack_fraction'] = float(group['is_attack'].mean())
        features['n_nodes'] = len(nodes)
        snapshots.append(features)
    return pd.DataFrame(snapshots)


def cohens_d(a, b):
    """Compute Cohen's d effect size."""
    a, b = np.array(a), np.array(b)
    na, nb = len(a), len(b)
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    if pooled_std == 0:
        return 0.0
    return float(abs(a.mean() - b.mean()) / pooled_std)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=== V8: Graph Spectral Experiment ===\n")

    # Load data
    print("Loading labeled train data...")
    df = common.load_labeled_train(columns=['timestamp', 'event_type', 'db', 'is_attack'])
    print(f"  Loaded {len(df):,} events")
    print(f"  Time range: {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  event_type values: {sorted(df['event_type'].dropna().unique())}")
    print(f"  db values: {sorted(df['db'].dropna().unique())}")
    print(f"  Attack fraction: {df['is_attack'].mean():.4f}")

    # ── Primary graph: event_type nodes (10 nodes) ───────────────────────────
    print("\nBuilding event_type spectral timeline...")
    tl_et = spectral_gap_timeline(
        df,
        snapshot_window=SNAPSHOT_WINDOW,
        cooccurrence_window=COOCCURRENCE_WINDOW,
        node_col='event_type',
    )
    print(f"  Snapshots: {len(tl_et)}")

    # ── Secondary graph: (event_type, db) composite nodes ────────────────────
    print("Building (event_type, db) composite spectral timeline...")
    df_db = df.dropna(subset=['db']).copy()
    df_db['event_type_db'] = df_db['event_type'].astype(str) + '__' + df_db['db'].astype(str)
    tl_etdb = spectral_gap_timeline(
        df_db,
        snapshot_window=SNAPSHOT_WINDOW,
        cooccurrence_window=COOCCURRENCE_WINDOW,
        node_col='event_type_db',
    )
    print(f"  Snapshots (event_type_db): {len(tl_etdb)}")

    # ── Statistical analysis ─────────────────────────────────────────────────
    def analyze(tl: pd.DataFrame, label: str) -> dict:
        normal = tl[tl['attack_fraction'] <= ATTACK_FRACTION_THRESHOLD]['spectral_gap'].values
        attack = tl[tl['attack_fraction'] > ATTACK_FRACTION_THRESHOLD]['spectral_gap'].values
        print(f"\n  [{label}]")
        print(f"    Normal snapshots: {len(normal)}, Attack snapshots: {len(attack)}")
        if len(normal) < 2 or len(attack) < 2:
            print("    Insufficient data for statistical test.")
            return {'label': label, 'n_normal': len(normal), 'n_attack': len(attack),
                    'verdict': 'INSUFFICIENT_DATA'}
        stat, p = mannwhitneyu(normal, attack, alternative='two-sided')
        d = cohens_d(normal, attack)
        print(f"    Normal gap: mean={normal.mean():.4f} std={normal.std():.4f}")
        print(f"    Attack gap: mean={attack.mean():.4f} std={attack.std():.4f}")
        print(f"    Mann-Whitney U={stat:.1f}, p={p:.6f}")
        print(f"    Cohen's d={d:.4f}")
        if p < 0.05 and d > 0.5:
            verdict = 'PASS'
        elif p < 0.05 and 0.2 <= d <= 0.5:
            verdict = 'PARTIAL_PASS'
        else:
            verdict = 'FAIL'
        print(f"    Verdict: {verdict}")
        return {
            'label': label,
            'n_normal_snapshots': int(len(normal)),
            'n_attack_snapshots': int(len(attack)),
            'normal_spectral_gap_mean': float(normal.mean()),
            'normal_spectral_gap_std': float(normal.std()),
            'attack_spectral_gap_mean': float(attack.mean()),
            'attack_spectral_gap_std': float(attack.std()),
            'mannwhitney_statistic': float(stat),
            'mannwhitney_p': float(p),
            'cohens_d': float(d),
            'verdict': verdict,
        }

    stats_et = analyze(tl_et, 'event_type')
    stats_etdb = analyze(tl_etdb, 'event_type_db')

    # ── Overall verdict ──────────────────────────────────────────────────────
    verdicts = [stats_et.get('verdict', 'FAIL'), stats_etdb.get('verdict', 'FAIL')]
    if 'PASS' in verdicts:
        overall_verdict = 'PASS'
    elif 'PARTIAL_PASS' in verdicts:
        overall_verdict = 'PARTIAL_PASS'
    else:
        overall_verdict = 'FAIL'
    print(f"\n  Overall Verdict: {overall_verdict}")

    # ── Plot 1: Spectral gap timeline ────────────────────────────────────────
    print("\nGenerating spectral_gap_timeline.png...")
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=False)

    for ax, tl, title in [
        (axes[0], tl_et, 'event_type graph (10 nodes)'),
        (axes[1], tl_etdb, '(event_type, db) graph (~40 nodes)'),
    ]:
        if tl.empty:
            ax.set_title(f'{title} — no data')
            continue
        times = pd.to_datetime(tl['timestamp'])
        gaps = tl['spectral_gap'].values
        attack_frac = tl['attack_fraction'].values

        # Shade attack periods (attack_fraction > threshold)
        ax.fill_between(range(len(times)), 0, 1, where=(attack_frac > ATTACK_FRACTION_THRESHOLD),
                        transform=ax.get_xaxis_transform(), alpha=0.25, color='red', label='Attack period')
        ax.plot(range(len(times)), gaps, color='steelblue', linewidth=1.5, label='Spectral gap')
        ax.scatter(range(len(times)),
                   np.where(attack_frac > ATTACK_FRACTION_THRESHOLD, gaps, np.nan),
                   color='red', s=25, zorder=5, label='Attack snapshot')
        ax.scatter(range(len(times)),
                   np.where(attack_frac <= ATTACK_FRACTION_THRESHOLD, gaps, np.nan),
                   color='steelblue', s=15, zorder=5, label='Normal snapshot')

        ax.set_title(f'Spectral Gap Timeline — {title}', fontsize=11)
        ax.set_xlabel('Snapshot index (30-min windows)')
        ax.set_ylabel('Spectral gap (λ₂ − λ₁)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'spectral_gap_timeline.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved spectral_gap_timeline.png")

    # ── Plot 2: Eigenvalue distributions ─────────────────────────────────────
    print("Generating eigenvalue_distributions.png...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, tl, title in [
        (axes[0], tl_et, 'event_type graph'),
        (axes[1], tl_etdb, '(event_type, db) graph'),
    ]:
        if tl.empty:
            ax.set_title(f'{title} — no data')
            continue
        normal_mask = tl['attack_fraction'] <= ATTACK_FRACTION_THRESHOLD
        attack_mask = tl['attack_fraction'] > ATTACK_FRACTION_THRESHOLD

        # Collect spectral gaps for box plot
        data_normal = tl.loc[normal_mask, 'spectral_gap'].values
        data_attack = tl.loc[attack_mask, 'spectral_gap'].values

        box_data = []
        labels = []
        if len(data_normal) > 0:
            box_data.append(data_normal)
            labels.append(f'Normal\n(n={len(data_normal)})')
        if len(data_attack) > 0:
            box_data.append(data_attack)
            labels.append(f'Attack\n(n={len(data_attack)})')

        if box_data:
            bp = ax.boxplot(box_data, labels=labels, patch_artist=True,
                            medianprops=dict(color='black', linewidth=2))
            colors = ['steelblue', 'tomato']
            for patch, color in zip(bp['boxes'], colors[:len(box_data)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        ax.set_title(f'Spectral Gap Distribution\n{title}', fontsize=11)
        ax.set_ylabel('Spectral gap (λ₂ − λ₁)')
        ax.grid(True, alpha=0.3, axis='y')

        # Annotate with stats if both groups present
        if len(data_normal) >= 2 and len(data_attack) >= 2:
            stat, p = mannwhitneyu(data_normal, data_attack, alternative='two-sided')
            d = cohens_d(data_normal, data_attack)
            ax.text(0.98, 0.98, f"p={p:.4f}\nd={d:.3f}",
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'eigenvalue_distributions.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved eigenvalue_distributions.png")

    # ── Save report ───────────────────────────────────────────────────────────
    report = {
        'experiment': 'V8_graph_spectral',
        'parameters': {
            'cooccurrence_window': COOCCURRENCE_WINDOW,
            'snapshot_window': SNAPSHOT_WINDOW,
            'attack_fraction_threshold': ATTACK_FRACTION_THRESHOLD,
        },
        'results': {
            'event_type_graph': stats_et,
            'event_type_db_graph': stats_etdb,
        },
        'verdict': overall_verdict,
        'verdict_reason': (
            'PASS if p<0.05 AND Cohen\'s d>0.5; '
            'PARTIAL_PASS if p<0.05 and 0.2<=d<=0.5; FAIL otherwise'
        ),
    }
    common.save_report(report, OUT_DIR / 'v8_report.json')
    print(f"\nDone. Overall verdict: {overall_verdict}")


if __name__ == '__main__':
    main()

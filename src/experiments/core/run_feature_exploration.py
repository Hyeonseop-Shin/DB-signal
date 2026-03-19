"""Feature Exploration: Raw labeled/train data analysis to find untapped features.

Analyzes columns not in features_v3 to identify discriminative signals that could
break the AUC 0.926 ceiling. Covers:
  1. Raw feature profiling (distribution normal vs attack)
  2. Session-level analysis (source_ip + thread_id grouping)
  3. Source IP analysis
  4. Query text analysis (T1190 SQL injection)
  5. Error code analysis
  6. Temporal patterns within sessions (inter-event timing, burst detection)

Output: results/feature_exploration/raw_feature_analysis.json + .png plots
"""

import sys
import time
import json
import re
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

OUTPUT_DIR = Path('/workspace/dbsignal/results/feature_exploration')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 500_000
RANDOM_STATE = 42

# SQL keywords to scan for injection patterns
SQL_INJECTION_KEYWORDS = [
    'union', 'drop', 'information_schema', 'sleep(', 'benchmark(',
    'exec(', 'xp_', 'load_file', 'outfile', 'char(', 'concat(',
    'select.*from', "' or ", "' and ", '--', '/*', '*/',
    '1=1', '1 =1', '1= 1',
]

LOAD_COLS = [
    'timestamp', 'event_type', 'source_ip', 'user', 'thread_id',
    'db', 'query', 'query_time', 'lock_time', 'rows_examined',
    'rows_sent', 'bytes_sent', 'bytes_received', 'affected_rows',
    'error_code', 'severity', 'is_attack', 'mitre_technique',
]


# ── helpers ──────────────────────────────────────────────────────────────────

def _safe_ks(a: np.ndarray, b: np.ndarray) -> float:
    """KS-statistic between two 1-D arrays (higher = more discriminative)."""
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        stat, _ = stats.ks_2samp(a, b)
    return float(stat)


def _cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size between two groups."""
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled_std = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2 + 1e-12)
    return float(abs(a.mean() - b.mean()) / pooled_std)


def _auc_from_ks(ks: float) -> float:
    """Rough AUC estimate from KS statistic: AUC ≈ 0.5 + KS/2."""
    return 0.5 + ks / 2.0


def _summarise_numeric(col: pd.Series, mask_attack: pd.Series) -> dict:
    """Return distribution summary for normal vs attack, plus KS and Cohen's d."""
    normal = col[~mask_attack].dropna().values
    attack = col[mask_attack].dropna().values
    ks = _safe_ks(normal, attack)
    return {
        'normal_mean': float(np.mean(normal)) if len(normal) else None,
        'normal_median': float(np.median(normal)) if len(normal) else None,
        'normal_std': float(np.std(normal)) if len(normal) else None,
        'attack_mean': float(np.mean(attack)) if len(attack) else None,
        'attack_median': float(np.median(attack)) if len(attack) else None,
        'attack_std': float(np.std(attack)) if len(attack) else None,
        'ks_stat': ks,
        'approx_auc': _auc_from_ks(ks),
        'cohen_d': _cohen_d(normal, attack),
        'normal_n': int(len(normal)),
        'attack_n': int(len(attack)),
    }


# ── 1. Load data ──────────────────────────────────────────────────────────────

def load_sample() -> pd.DataFrame:
    print(f"\n[1/6] Loading {SAMPLE_SIZE:,} sampled rows from labeled/train …")
    df = pd.read_parquet(
        common.DATA_DIR / 'labeled' / 'train' / 'events.parquet',
        columns=LOAD_COLS,
    )
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    print(f"  Full dataset: {len(df):,} rows. Sampling {SAMPLE_SIZE:,} …")
    df = df.sample(min(SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"  Sampled: {len(df):,} rows  |  attack rate: {df['is_attack'].mean():.3%}")
    return df


# ── 2. Raw feature profiling ──────────────────────────────────────────────────

def profile_raw_features(df: pd.DataFrame) -> dict:
    print("\n[2/6] Profiling raw numeric features …")
    mask = df['is_attack']

    numeric_cols = [
        'query_time', 'lock_time', 'rows_examined', 'rows_sent',
        'bytes_sent', 'bytes_received', 'affected_rows',
    ]
    results = {}
    for col in numeric_cols:
        if col not in df.columns:
            continue
        # Clip extreme outliers for readability
        series = pd.to_numeric(df[col], errors='coerce')
        info = _summarise_numeric(series, mask)
        results[col] = info
        print(f"  {col:20s} KS={info['ks_stat']:.3f}  approx_AUC={info['approx_auc']:.3f}  "
              f"Cohen_d={info['cohen_d']:.3f}")

    # event_type distribution
    print("\n  event_type distribution (attack vs normal):")
    et_normal = df[~mask]['event_type'].value_counts(normalize=True).head(10)
    et_attack = df[mask]['event_type'].value_counts(normalize=True).head(10)
    et_summary = {
        'normal_top10': et_normal.to_dict(),
        'attack_top10': et_attack.to_dict(),
    }
    print("    Normal:", et_normal.head(5).to_dict())
    print("    Attack:", et_attack.head(5).to_dict())

    # severity distribution
    if 'severity' in df.columns:
        sev_normal = df[~mask]['severity'].value_counts(normalize=True).to_dict()
        sev_attack = df[mask]['severity'].value_counts(normalize=True).to_dict()
        sev_summary = {'normal': sev_normal, 'attack': sev_attack}
        print(f"  severity  normal={sev_normal}  attack={sev_attack}")
    else:
        sev_summary = {}

    # Plot numeric KS scores
    if results:
        fig, ax = plt.subplots(figsize=(10, 4))
        names = list(results.keys())
        ks_vals = [results[c]['ks_stat'] for c in names]
        auc_vals = [results[c]['approx_auc'] for c in names]
        x = np.arange(len(names))
        bars = ax.bar(x, ks_vals, color='steelblue', alpha=0.7, label='KS stat')
        ax.axhline(0.3, color='red', linestyle='--', alpha=0.7, label='KS=0.3 threshold')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha='right')
        ax.set_ylabel('KS Statistic (normal vs attack)')
        ax.set_title('Feature Discriminability: KS Statistic (higher = more discriminative)')
        ax.legend()
        for bar, auc in zip(bars, auc_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'AUC≈{auc:.2f}', ha='center', va='bottom', fontsize=8)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'feature_ks_scores.png', dpi=120)
        plt.close()
        print("  Saved feature_ks_scores.png")

    return {'numeric_features': results, 'event_type': et_summary, 'severity': sev_summary}


# ── 3. Session-level analysis ─────────────────────────────────────────────────

def session_analysis(df: pd.DataFrame) -> dict:
    print("\n[3/6] Session-level analysis (source_ip + thread_id) …")
    df2 = df.dropna(subset=['source_ip', 'thread_id']).copy()
    df2['thread_id'] = df2['thread_id'].astype(str)

    sessions = df2.groupby(['source_ip', 'thread_id']).agg(
        n_events=('timestamp', 'count'),
        n_attack=('is_attack', 'sum'),
        event_types=('event_type', lambda x: x.nunique()),
        duration_s=('timestamp', lambda x: (x.max() - x.min()).total_seconds()),
        mean_query_time=('query_time', 'mean'),
        has_error=('error_code', lambda x: (pd.to_numeric(x, errors='coerce').fillna(0) > 0).any()),
    ).reset_index()

    sessions['is_attack_session'] = sessions['n_attack'] > 0
    sessions['attack_rate'] = sessions['n_attack'] / sessions['n_events']

    total_sessions = len(sessions)
    attack_sessions = sessions['is_attack_session'].sum()
    print(f"  Total sessions: {total_sessions:,}")
    print(f"  Attack sessions: {attack_sessions:,} ({attack_sessions/total_sessions:.2%})")

    mask_s = sessions['is_attack_session']

    session_numeric = {
        'n_events_per_session': _summarise_numeric(sessions['n_events'], mask_s),
        'duration_seconds': _summarise_numeric(sessions['duration_s'], mask_s),
        'event_types_per_session': _summarise_numeric(sessions['event_types'], mask_s),
        'mean_query_time_in_session': _summarise_numeric(sessions['mean_query_time'], mask_s),
    }

    for feat, info in session_numeric.items():
        print(f"  {feat:35s} KS={info['ks_stat']:.3f}  approx_AUC={info['approx_auc']:.3f}")

    has_error_rate = {
        'normal': float(sessions[~mask_s]['has_error'].mean()),
        'attack': float(sessions[mask_s]['has_error'].mean()),
    }
    print(f"  has_error_rate: normal={has_error_rate['normal']:.3f}  attack={has_error_rate['attack']:.3f}")

    # Attack rate distribution per session
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(sessions[~mask_s]['n_events'].clip(0, 200), bins=50,
                 alpha=0.6, label='Normal', color='steelblue', density=True)
    axes[0].hist(sessions[mask_s]['n_events'].clip(0, 200), bins=50,
                 alpha=0.6, label='Attack', color='tomato', density=True)
    axes[0].set_xlabel('Events per Session (clipped at 200)')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Session Size: Normal vs Attack')
    axes[0].legend()

    axes[1].hist(sessions[~mask_s]['duration_s'].clip(0, 3600), bins=50,
                 alpha=0.6, label='Normal', color='steelblue', density=True)
    axes[1].hist(sessions[mask_s]['duration_s'].clip(0, 3600), bins=50,
                 alpha=0.6, label='Attack', color='tomato', density=True)
    axes[1].set_xlabel('Session Duration in Seconds (clipped at 3600)')
    axes[1].set_ylabel('Density')
    axes[1].set_title('Session Duration: Normal vs Attack')
    axes[1].legend()

    plt.suptitle('Session-Level Feature Distributions')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'session_level_distributions.png', dpi=120)
    plt.close()
    print("  Saved session_level_distributions.png")

    return {
        'total_sessions': int(total_sessions),
        'attack_sessions': int(attack_sessions),
        'attack_session_rate': float(attack_sessions / total_sessions),
        'session_numeric_features': session_numeric,
        'has_error_rate': has_error_rate,
    }


# ── 4. Source IP analysis ─────────────────────────────────────────────────────

def source_ip_analysis(df: pd.DataFrame) -> dict:
    print("\n[4/6] Source IP analysis …")
    mask = df['is_attack']

    unique_ips_normal = df[~mask]['source_ip'].nunique()
    unique_ips_attack = df[mask]['source_ip'].nunique()
    print(f"  Unique IPs — normal: {unique_ips_normal:,}  attack: {unique_ips_attack:,}")

    ip_stats = df.groupby('source_ip').agg(
        total_events=('is_attack', 'count'),
        attack_events=('is_attack', 'sum'),
    ).reset_index()
    ip_stats['attack_rate'] = ip_stats['attack_events'] / ip_stats['total_events']
    ip_stats['is_pure_attack'] = ip_stats['attack_rate'] == 1.0
    ip_stats['is_pure_normal'] = ip_stats['attack_rate'] == 0.0

    pure_attack_ips = ip_stats['is_pure_attack'].sum()
    pure_normal_ips = ip_stats['is_pure_normal'].sum()
    mixed_ips = len(ip_stats) - pure_attack_ips - pure_normal_ips
    print(f"  Pure-attack IPs: {pure_attack_ips:,}  Pure-normal IPs: {pure_normal_ips:,}  Mixed: {mixed_ips:,}")

    # IP concentration for attack events
    top10_attack_ips = ip_stats.nlargest(10, 'attack_events')[
        ['source_ip', 'total_events', 'attack_events', 'attack_rate']
    ]
    print("  Top 10 IPs by attack events:")
    print(top10_attack_ips.to_string(index=False))

    # ip_attack_rate as event-level feature: discriminability
    df2 = df.merge(
        ip_stats[['source_ip', 'attack_rate']].rename(columns={'attack_rate': 'ip_attack_rate'}),
        on='source_ip', how='left',
    )
    ip_ks = _safe_ks(
        df2.loc[~mask, 'ip_attack_rate'].values,
        df2.loc[mask, 'ip_attack_rate'].values,
    )
    print(f"  ip_attack_rate (event-level) KS={ip_ks:.3f}  approx_AUC={_auc_from_ks(ip_ks):.3f}")

    # events_per_ip
    events_per_ip_normal = ip_stats[ip_stats['is_pure_normal']]['total_events']
    events_per_ip_attack = ip_stats[ip_stats['is_pure_attack']]['total_events']
    concentration_ks = _safe_ks(events_per_ip_normal.values, events_per_ip_attack.values)
    print(f"  events_per_ip (pure attack vs pure normal) KS={concentration_ks:.3f}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ip_stats[ip_stats['is_pure_normal']]['total_events'].clip(0, 5000),
            bins=50, alpha=0.6, label='Pure-Normal IPs', color='steelblue', density=True)
    ax.hist(ip_stats[ip_stats['is_pure_attack']]['total_events'].clip(0, 5000),
            bins=50, alpha=0.6, label='Pure-Attack IPs', color='tomato', density=True)
    ax.set_xlabel('Events per IP (clipped at 5000)')
    ax.set_title('IP Concentration: Normal vs Attack IPs')
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'ip_concentration.png', dpi=120)
    plt.close()
    print("  Saved ip_concentration.png")

    return {
        'unique_ips_normal': int(unique_ips_normal),
        'unique_ips_attack': int(unique_ips_attack),
        'pure_attack_ips': int(pure_attack_ips),
        'pure_normal_ips': int(pure_normal_ips),
        'mixed_ips': int(mixed_ips),
        'ip_attack_rate_ks': float(ip_ks),
        'ip_attack_rate_approx_auc': float(_auc_from_ks(ip_ks)),
        'ip_concentration_ks': float(concentration_ks),
        'top10_attack_ips': top10_attack_ips.to_dict(orient='records'),
    }


# ── 5. Query text analysis (T1190 SQL injection) ──────────────────────────────

def query_text_analysis(df: pd.DataFrame) -> dict:
    print("\n[5/6] Query text analysis (T1190 SQL injection) …")
    t1190_mask = df['mitre_technique'] == 'T1190'
    normal_mask = ~df['is_attack']

    q_col = df['query'].fillna('')
    q_normal = q_col[normal_mask]
    q_attack_t1190 = q_col[t1190_mask]

    print(f"  Normal QUERY events: {len(q_normal):,}  T1190 events: {len(q_attack_t1190):,}")

    # Query length
    len_normal = q_normal.str.len()
    len_t1190 = q_attack_t1190.str.len()
    len_ks = _safe_ks(len_normal.values, len_t1190.values)
    print(f"  Query length — normal mean={len_normal.mean():.1f}  T1190 mean={len_t1190.mean():.1f}  "
          f"KS={len_ks:.3f}  approx_AUC={_auc_from_ks(len_ks):.3f}")

    # SQL keyword hit rates
    keyword_results = {}
    q_normal_lower = q_normal.str.lower()
    q_t1190_lower = q_attack_t1190.str.lower()

    for kw in SQL_INJECTION_KEYWORDS:
        rate_normal = float(q_normal_lower.str.contains(kw, regex=False, na=False).mean())
        rate_t1190 = float(q_t1190_lower.str.contains(kw, regex=False, na=False).mean())
        lift = (rate_t1190 / (rate_normal + 1e-9))
        keyword_results[kw] = {
            'rate_normal': rate_normal,
            'rate_t1190': rate_t1190,
            'lift': float(lift),
        }

    # Sort by lift
    top_kw = sorted(keyword_results.items(), key=lambda x: x[1]['lift'], reverse=True)
    print("  Top SQL injection keyword lifts (T1190 / normal):")
    for kw, info in top_kw[:10]:
        print(f"    {kw!r:30s} normal={info['rate_normal']:.4f}  "
              f"T1190={info['rate_t1190']:.4f}  lift={info['lift']:.1f}x")

    # Plot top keywords
    top15 = top_kw[:15]
    if top15:
        names = [k for k, _ in top15]
        lifts = [v['lift'] for _, v in top15]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(len(names)), lifts, color='tomato', alpha=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha='right', fontsize=8)
        ax.set_ylabel('Lift (T1190 rate / normal rate)')
        ax.set_title('SQL Injection Keywords: T1190 vs Normal Lift')
        ax.axhline(1.0, color='grey', linestyle='--', alpha=0.5, label='lift=1 (no effect)')
        ax.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'query_keyword_lift.png', dpi=120)
        plt.close()
        print("  Saved query_keyword_lift.png")

    return {
        'normal_query_count': int(len(q_normal)),
        't1190_query_count': int(len(q_attack_t1190)),
        'query_length_ks': float(len_ks),
        'query_length_approx_auc': float(_auc_from_ks(len_ks)),
        'normal_mean_query_len': float(len_normal.mean()) if len(len_normal) else None,
        't1190_mean_query_len': float(len_t1190.mean()) if len(len_t1190) else None,
        'keyword_analysis': keyword_results,
        'top_keywords_by_lift': [k for k, _ in top_kw[:10]],
    }


# ── 6. Error code analysis ────────────────────────────────────────────────────

def error_code_analysis(df: pd.DataFrame) -> dict:
    print("\n[6a/6] Error code analysis …")
    df2 = df.copy()
    df2['error_numeric'] = pd.to_numeric(df2['error_code'], errors='coerce').fillna(0)
    df2['has_error'] = df2['error_numeric'] > 0

    mask = df2['is_attack']
    normal_error_rate = float(df2[~mask]['has_error'].mean())
    attack_error_rate = float(df2[mask]['has_error'].mean())
    print(f"  Has-error rate — normal: {normal_error_rate:.4f}  attack: {attack_error_rate:.4f}")

    # Per-technique error rates
    tech_error = df2[mask].groupby('mitre_technique')['has_error'].mean().sort_values(ascending=False)
    print("  Error rate per attack technique:")
    print(tech_error.to_string())

    # Top error codes for attacks
    top_errors_attack = df2[mask]['error_code'].value_counts().head(15)
    top_errors_normal = df2[~mask]['error_code'].value_counts().head(15)
    print("  Top error codes (attack):", top_errors_attack.head(5).to_dict())

    # KS on error numeric value
    ks_err = _safe_ks(df2[~mask]['error_numeric'].values, df2[mask]['error_numeric'].values)
    print(f"  error_code KS={ks_err:.3f}  approx_AUC={_auc_from_ks(ks_err):.3f}")

    return {
        'normal_error_rate': normal_error_rate,
        'attack_error_rate': attack_error_rate,
        'error_rate_lift': float(attack_error_rate / (normal_error_rate + 1e-9)),
        'error_code_ks': float(ks_err),
        'error_code_approx_auc': float(_auc_from_ks(ks_err)),
        'tech_error_rates': tech_error.to_dict(),
        'top_errors_attack': top_errors_attack.to_dict(),
        'top_errors_normal': top_errors_normal.to_dict(),
    }


# ── 7. Temporal pattern within sessions ───────────────────────────────────────

def temporal_session_analysis(df: pd.DataFrame) -> dict:
    print("\n[6b/6] Temporal patterns within sessions …")
    df2 = df.dropna(subset=['source_ip', 'thread_id']).copy()
    df2['thread_id'] = df2['thread_id'].astype(str)
    df2 = df2.sort_values(['source_ip', 'thread_id', 'timestamp'])

    # Inter-event time within sessions
    df2['iet_seconds'] = (
        df2.groupby(['source_ip', 'thread_id'])['timestamp']
        .diff()
        .dt.total_seconds()
    )

    # Per-session inter-event time statistics
    session_iet = df2.groupby(['source_ip', 'thread_id']).agg(
        n_attack=('is_attack', 'sum'),
        mean_iet=('iet_seconds', 'mean'),
        min_iet=('iet_seconds', 'min'),
        std_iet=('iet_seconds', 'std'),
    ).reset_index()
    session_iet['is_attack_session'] = session_iet['n_attack'] > 0
    mask_s = session_iet['is_attack_session']

    iet_mean_ks = _safe_ks(
        session_iet[~mask_s]['mean_iet'].dropna().values,
        session_iet[mask_s]['mean_iet'].dropna().values,
    )
    iet_min_ks = _safe_ks(
        session_iet[~mask_s]['min_iet'].dropna().values,
        session_iet[mask_s]['min_iet'].dropna().values,
    )
    print(f"  mean_IET per session   KS={iet_mean_ks:.3f}  approx_AUC={_auc_from_ks(iet_mean_ks):.3f}")
    print(f"  min_IET per session    KS={iet_min_ks:.3f}  approx_AUC={_auc_from_ks(iet_min_ks):.3f}")

    # Burst detection: events in 1-second windows per session
    # Use rolling count as a proxy: count events within each session in 60-second windows
    df2['ts_epoch'] = df2['timestamp'].astype(np.int64) / 1e9

    def burst_rate(grp):
        """Fraction of events that occur within 1s of previous event (burst proxy)."""
        iets = grp['iet_seconds'].dropna()
        if len(iets) == 0:
            return 0.0
        return float((iets < 1.0).mean())

    session_bursts = df2.groupby(['source_ip', 'thread_id']).apply(
        burst_rate, include_groups=False
    ).reset_index(name='burst_rate')
    session_bursts2 = session_iet[['source_ip', 'thread_id', 'is_attack_session']].merge(
        session_bursts, on=['source_ip', 'thread_id'], how='left'
    )
    burst_ks = _safe_ks(
        session_bursts2[~session_bursts2['is_attack_session']]['burst_rate'].values,
        session_bursts2[session_bursts2['is_attack_session']]['burst_rate'].values,
    )
    print(f"  burst_rate per session KS={burst_ks:.3f}  approx_AUC={_auc_from_ks(burst_ks):.3f}")

    # Plot IET distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    normal_iet = session_iet[~mask_s]['mean_iet'].dropna().clip(0, 300)
    attack_iet = session_iet[mask_s]['mean_iet'].dropna().clip(0, 300)
    axes[0].hist(normal_iet, bins=50, alpha=0.6, label='Normal Sessions',
                 color='steelblue', density=True)
    axes[0].hist(attack_iet, bins=50, alpha=0.6, label='Attack Sessions',
                 color='tomato', density=True)
    axes[0].set_xlabel('Mean Inter-Event Time (s, clipped at 300)')
    axes[0].set_title(f'Session Mean IET  (KS={iet_mean_ks:.3f})')
    axes[0].legend()

    normal_burst = session_bursts2[~session_bursts2['is_attack_session']]['burst_rate']
    attack_burst = session_bursts2[session_bursts2['is_attack_session']]['burst_rate']
    axes[1].hist(normal_burst, bins=30, alpha=0.6, label='Normal Sessions',
                 color='steelblue', density=True)
    axes[1].hist(attack_burst, bins=30, alpha=0.6, label='Attack Sessions',
                 color='tomato', density=True)
    axes[1].set_xlabel('Burst Rate (fraction of IET < 1s)')
    axes[1].set_title(f'Session Burst Rate  (KS={burst_ks:.3f})')
    axes[1].legend()

    plt.suptitle('Temporal Patterns Within Sessions')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'session_temporal_patterns.png', dpi=120)
    plt.close()
    print("  Saved session_temporal_patterns.png")

    return {
        'mean_iet_ks': float(iet_mean_ks),
        'mean_iet_approx_auc': float(_auc_from_ks(iet_mean_ks)),
        'min_iet_ks': float(iet_min_ks),
        'min_iet_approx_auc': float(_auc_from_ks(iet_min_ks)),
        'burst_rate_ks': float(burst_ks),
        'burst_rate_approx_auc': float(_auc_from_ks(burst_ks)),
        'mean_iet_normal': float(session_iet[~mask_s]['mean_iet'].median()) if (~mask_s).any() else None,
        'mean_iet_attack': float(session_iet[mask_s]['mean_iet'].median()) if mask_s.any() else None,
    }


# ── Summary ───────────────────────────────────────────────────────────────────

def build_summary(raw: dict, session: dict, ip: dict, query: dict,
                  error: dict, temporal: dict) -> dict:
    """Rank all candidate features by approx_AUC and emit recommendations."""
    candidates = []

    for name, info in raw.get('numeric_features', {}).items():
        candidates.append({
            'feature': name,
            'group': 'raw_numeric',
            'ks_stat': info['ks_stat'],
            'approx_auc': info['approx_auc'],
            'cohen_d': info['cohen_d'],
        })

    session_feats = session.get('session_numeric_features', {})
    for name, info in session_feats.items():
        candidates.append({
            'feature': f'session_{name}',
            'group': 'session_level',
            'ks_stat': info['ks_stat'],
            'approx_auc': info['approx_auc'],
            'cohen_d': info.get('cohen_d', 0.0),
        })

    candidates.append({
        'feature': 'ip_attack_rate',
        'group': 'ip_level',
        'ks_stat': ip.get('ip_attack_rate_ks', 0),
        'approx_auc': ip.get('ip_attack_rate_approx_auc', 0),
        'cohen_d': 0.0,
    })

    candidates.append({
        'feature': 'query_length',
        'group': 'query_text',
        'ks_stat': query.get('query_length_ks', 0),
        'approx_auc': query.get('query_length_approx_auc', 0),
        'cohen_d': 0.0,
    })

    candidates.append({
        'feature': 'has_error_code',
        'group': 'error',
        'ks_stat': error.get('error_code_ks', 0),
        'approx_auc': error.get('error_code_approx_auc', 0),
        'cohen_d': 0.0,
    })

    candidates.append({
        'feature': 'session_mean_IET',
        'group': 'temporal',
        'ks_stat': temporal.get('mean_iet_ks', 0),
        'approx_auc': temporal.get('mean_iet_approx_auc', 0),
        'cohen_d': 0.0,
    })

    candidates.append({
        'feature': 'session_burst_rate',
        'group': 'temporal',
        'ks_stat': temporal.get('burst_rate_ks', 0),
        'approx_auc': temporal.get('burst_rate_approx_auc', 0),
        'cohen_d': 0.0,
    })

    candidates.sort(key=lambda x: x['approx_auc'], reverse=True)

    top_features = [c['feature'] for c in candidates if c['approx_auc'] >= 0.6]
    print("\n=== SUMMARY: Features with approx_AUC >= 0.60 ===")
    for c in candidates:
        mark = '**' if c['approx_auc'] >= 0.60 else '  '
        print(f"  {mark} {c['feature']:40s} approx_AUC={c['approx_auc']:.3f}  KS={c['ks_stat']:.3f}")

    recommendations = []
    for c in candidates[:5]:
        recommendations.append(
            f"{c['feature']} (approx_AUC={c['approx_auc']:.3f}, group={c['group']})"
        )

    return {
        'all_candidates_ranked': candidates,
        'high_value_features': top_features,
        'top5_recommendations': recommendations,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("=== Feature Exploration: Untapped Raw Features ===")

    df = load_sample()

    raw = profile_raw_features(df)
    session = session_analysis(df)
    ip = source_ip_analysis(df)
    query = query_text_analysis(df)
    error = error_code_analysis(df)
    temporal = temporal_session_analysis(df)

    summary = build_summary(raw, session, ip, query, error, temporal)

    report = {
        'experiment': 'feature_exploration',
        'description': 'Analysis of raw labeled/train features not in features_v3',
        'sample_size': SAMPLE_SIZE,
        'raw_feature_profiling': raw,
        'session_analysis': session,
        'source_ip_analysis': ip,
        'query_text_analysis': query,
        'error_code_analysis': error,
        'temporal_session_analysis': temporal,
        'summary': summary,
        'elapsed_seconds': round(time.time() - t0, 1),
    }

    out_path = OUTPUT_DIR / 'raw_feature_analysis.json'
    common.save_report(report, out_path)

    print(f"\n=== Top 5 Feature Recommendations ===")
    for i, rec in enumerate(summary['top5_recommendations'], 1):
        print(f"  {i}. {rec}")

    print(f"\nElapsed: {time.time() - t0:.1f}s")
    print(f"Results in: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()

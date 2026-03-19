"""Shared utilities for DBSignal experiments."""
import numpy as np
import pandas as pd
import json
from pathlib import Path

DATA_DIR = Path('/workspace/dbsignal/data')
RESULTS_DIR = Path('/workspace/dbsignal/results')


def load_normal_only() -> pd.DataFrame:
    """Load normal_only/events.parquet with timestamp, event_type, log_source."""
    df = pd.read_parquet(
        DATA_DIR / 'normal_only' / 'events.parquet',
        columns=['timestamp', 'event_type', 'log_source'],
    )
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    return df


def load_labeled_train(columns: list[str] | None = None, include_augmented: bool = False) -> pd.DataFrame:
    """Load labeled/train/events.parquet. Specify columns to limit memory.

    Args:
        columns: Columns to load. None = default set.
        include_augmented: If True, append augmented/tabddpm_v3 synthetic data.
    """
    default_cols = [
        'timestamp', 'event_type', 'log_source',
        'is_attack', 'mitre_technique', 'scenario_id',
    ]
    cols = columns or default_cols
    df = pd.read_parquet(
        DATA_DIR / 'labeled' / 'train' / 'events.parquet',
        columns=cols,
    )
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    if include_augmented:
        aug_path = DATA_DIR / 'augmented' / 'tabddpm_v3' / 'events.parquet'
        if aug_path.exists():
            aug_cols = [c for c in cols if c != 'scenario_id']  # aug may lack some cols
            try:
                aug = pd.read_parquet(aug_path, columns=aug_cols)
                aug['timestamp'] = pd.to_datetime(aug['timestamp'], utc=True)
                for c in cols:
                    if c not in aug.columns:
                        aug[c] = None
                df = pd.concat([df, aug[cols]], ignore_index=True)
                df = df.sort_values('timestamp').reset_index(drop=True)
                print(f"  [common] Augmented data merged: +{len(aug)} events (total {len(df)})")
            except Exception as e:
                print(f"  [common] Warning: failed to load augmented data: {e}")
    return df


def build_channel_timeseries(
    df: pd.DataFrame,
    bin_size: str = '60s',
    split_query_by_source: bool = False,
    channels: list[str] | None = None,
) -> pd.DataFrame:
    """Bin events into per-channel time series.

    Args:
        df: Must have 'timestamp', 'event_type', and optionally 'log_source'.
        bin_size: Pandas freq string for binning.
        split_query_by_source: If True, QUERY events are split by log_source
            (e.g. QUERY__slow, QUERY__general).
        channels: If given, keep only these channel names.

    Returns:
        DataFrame with DatetimeIndex and one column per channel, values = event counts.
    """
    df = df.copy()
    if split_query_by_source:
        mask = df['event_type'] == 'QUERY'
        df['channel'] = df['event_type']
        df.loc[mask, 'channel'] = 'QUERY__' + df.loc[mask, 'log_source'].fillna('unknown')
    else:
        df['channel'] = df['event_type']

    if channels is not None:
        df = df[df['channel'].isin(channels)]

    ts = (
        df.groupby([pd.Grouper(key='timestamp', freq=bin_size), 'channel'])
        .size()
        .unstack(fill_value=0)
    )
    ts = ts.asfreq(bin_size, fill_value=0)
    return ts


def build_composite_matrix(ts_df: pd.DataFrame) -> np.ndarray:
    """Stack all channels into (n_bins, n_channels) float64 matrix."""
    return ts_df.values.astype(np.float64)


def get_attack_mask(df_labeled: pd.DataFrame, bin_size: str = '60s') -> pd.Series:
    """Boolean Series: True if any attack event falls in that bin."""
    ts_total = df_labeled.groupby(pd.Grouper(key='timestamp', freq=bin_size)).size()
    ts_attack = (
        df_labeled[df_labeled['is_attack'] == True]
        .groupby(pd.Grouper(key='timestamp', freq=bin_size))
        .size()
    )
    mask = ts_attack.reindex(ts_total.index, fill_value=0) > 0
    mask = mask.asfreq(bin_size, fill_value=False)
    return mask


def get_technique_labels(df_labeled: pd.DataFrame, bin_size: str = '60s') -> pd.Series:
    """Dominant mitre_technique per bin (mode of attack events), or 'Normal'."""
    df = df_labeled.copy()
    df['technique'] = df['mitre_technique'].fillna('Normal')

    def _dominant(grp):
        attacks = grp[grp != 'Normal']
        if len(attacks) == 0:
            return 'Normal'
        mode = attacks.mode()
        return mode.iloc[0] if len(mode) > 0 else 'Normal'

    return df.groupby(pd.Grouper(key='timestamp', freq=bin_size))['technique'].agg(_dominant)


def save_report(results: dict, path: str | Path):
    """Save JSON report to the given path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=_json_default)
    print(f"Saved: {path}")


def _json_default(obj):
    """JSON serializer for numpy/pandas types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)

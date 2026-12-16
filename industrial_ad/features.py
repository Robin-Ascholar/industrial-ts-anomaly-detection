import numpy as np
import pandas as pd


def causal_features(x):
    """逐段计算，不跨实验/切分；所有滚动统计仅使用当前与过去。"""
    frame = pd.DataFrame(x)
    parts = [x, np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])]
    for window in (10, 30):
        roll = frame.rolling(window, min_periods=1)
        parts += [roll.mean().to_numpy(), roll.std(ddof=0).to_numpy()]
    return np.concatenate(parts, axis=1)


def load_partition(path, warmup=120):
    """元数据与真实标签单独保留，模型输入只有 x/causal。"""
    with np.load(path, allow_pickle=False) as d:
        raw = {k: d[k] for k in d.files}
    order = list(dict.fromkeys(raw['segment_id']))
    keep, features = [], []
    for segment in order:
        idx = np.flatnonzero(raw['segment_id'] == segment)
        if not np.all(np.diff(raw['second'][idx]) == 1):
            raise ValueError('Non-contiguous segment')
        keep.append(idx[warmup:])
        features.append(causal_features(raw['x'][idx])[warmup:])
    keep = np.concatenate(keep)
    result = {k: v[keep] for k, v in raw.items()}
    result['causal'] = np.concatenate(features)
    result['fault_target'] = np.where(result['y'] == 1, result['fault'], 0)
    return result

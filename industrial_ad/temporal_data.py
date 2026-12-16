"""只依赖 NumPy 的窗口索引，供独立GPU训练环境与CPU审计共同使用。"""
import numpy as np


def raw_partition(path):
    with np.load(path,allow_pickle=False) as d:
        return {k:d[k] for k in d.files}


def eligible_indices(raw,warmup=120,only_run=None,stride=1):
    result=[]
    for segment in dict.fromkeys(raw['segment_id']):
        ids=np.flatnonzero(raw['segment_id']==segment)
        if not np.all(np.diff(ids)==1) or not np.all(np.diff(raw['second'][ids])==1):
            raise ValueError('Non-contiguous segment')
        if only_run is None or str(raw['run_id'][ids[0]])==only_run:
            result.append(ids[warmup::stride])
    return np.concatenate(result) if result else np.array([],dtype=int)


def make_windows(x,raw,indices,length,dimensions=24):
    if not 1<=length<=120:raise ValueError('Window outside frozen warmup')
    if not len(indices):raise ValueError('No targets')
    starts=indices-length
    if starts.min()<0:raise ValueError('Insufficient history')
    if not np.all(raw['segment_id'][starts]==raw['segment_id'][indices]):
        raise ValueError('Window crosses a split/run boundary')
    # The final entry is x[t-1], not the forecast target x[t].
    view=np.lib.stride_tricks.sliding_window_view(x[:,:dimensions],length,axis=0)
    return np.ascontiguousarray(view[starts].transpose(0,2,1),dtype=np.float32)


def standardizer(raw,warmup=120):
    ids=eligible_indices(raw,warmup,only_run='T1')
    if not len(ids) or raw['y'][ids].any():raise ValueError('Expected normal T1')
    mean=raw['x'][ids].mean(0);scale=raw['x'][ids].std(0)
    return mean,np.where(scale>0,scale,1.),ids

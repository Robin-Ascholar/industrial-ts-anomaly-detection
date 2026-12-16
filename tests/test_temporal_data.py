import numpy as np
import pytest

from industrial_ad.temporal_data import eligible_indices,make_windows,raw_partition,standardizer
from industrial_ad.common import ROOT


def test_forecast_window_excludes_target():
    x=np.arange(180*24).reshape(180,24)
    raw=dict(segment_id=np.array(['a']*180),run_id=np.array(['T1']*180),second=np.arange(180))
    ids=eligible_indices(raw,warmup=120)
    windows=make_windows(x,raw,ids,60)
    np.testing.assert_array_equal(windows[0],x[60:120])
    np.testing.assert_array_equal(windows[-1,-1],x[178])
    changed=x.copy();changed[120:]+=10000
    np.testing.assert_array_equal(make_windows(changed,raw,ids[:1],60),windows[:1])


def test_windows_cannot_cross_segments():
    x=np.zeros((180,24));raw=dict(segment_id=np.array(['a']*100+['b']*80))
    with pytest.raises(ValueError):make_windows(x,raw,np.array([120]),60)


def test_temporal_alignment_and_training_scaler():
    folder=ROOT/'artifacts/data_v1'
    if not folder.exists():pytest.skip('real data required')
    raw=raw_partition(folder/'train.npz')
    mu,sd,ids=standardizer(raw)
    assert len(ids)==10252 and (raw['run_id'][ids]=='T1').all()
    np.testing.assert_allclose(mu,raw['x'][ids].mean(0),rtol=0,atol=0)
    val=raw_partition(folder/'validation.npz');vi=eligible_indices(val)
    assert len(vi)==16947
    assert make_windows(val['x'],val,vi,120,23).shape==(16947,120,23)


def test_sensor_ablation_removes_the_same_variable_from_each_feature_block():
    from industrial_ad.features import causal_features
    from industrial_ad.run_sensor_ablation import causal23
    x=np.random.default_rng(42).normal(size=(180,24))
    np.testing.assert_allclose(causal23(causal_features(x)),causal_features(x[:,:23]),rtol=1e-12,atol=1e-12)


def test_known_distance_has_no_access_to_labels():
    from industrial_ad.run_open_set import minimum_distance
    x=np.array([[0.,0.],[10.,10.]])
    distance=minimum_distance(x,np.array([[0.,0.],[1.,1.]]),np.eye(2))
    assert distance[0]==0 and distance[1]==81

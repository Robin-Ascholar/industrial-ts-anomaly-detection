import inspect
from pathlib import Path

import numpy as np
import pytest

from industrial_ad.common import ROOT, load_protocol, sha256
from industrial_ad.data import FEATURE_NAMES, evo_labels, interval_labels, read_runs, segments_for_run
from industrial_ad.features import causal_features, load_partition
from industrial_ad.metrics import detection_metrics, normal_threshold


def test_intervals_are_one_based_and_inclusive():
    assert interval_labels(6, [[2,3],[6,6]]).tolist() == [0,1,1,0,0,1]


@pytest.mark.parametrize('interval', [[[0,2]], [[2,7]], [[3,2]]])
def test_invalid_intervals_rejected(interval):
    with pytest.raises(ValueError):interval_labels(6, interval)


@pytest.mark.parametrize('fault,values,expected', [
    (1,[90,50,0],[0,1,1]), (2,[90,20,90],[0,1,0]),
    (3,[100,99,12],[0,1,1]), (4,[0,5,90],[0,1,1]),
    (5,[0,1,0],[0,1,0]), (6,[0,100,0],[0,1,0])])
def test_evolution_polarity_is_fault_specific(fault, values, expected):
    assert evo_labels(fault,np.array(values)).tolist()==expected


def test_causal_features_do_not_depend_on_future():
    x=np.random.default_rng(0).normal(size=(180,24))
    changed=x.copy();changed[100:]+=1000
    np.testing.assert_array_equal(causal_features(x)[:100],causal_features(changed)[:100])
    assert causal_features(x).shape==(180,144)


def test_fpr_and_recall_are_not_interchanged():
    m=detection_metrics([0,0,0,1,1],[0,.8,0,.9,.1],.5)
    assert m['fpr']==pytest.approx(1/3)
    assert m['recall']==.5 and m['precision']==.5
    assert m['fp']==1 and m['fn']==1


def test_one_class_auc_is_explicitly_undefined():
    m=detection_metrics([0,0],[.1,.8],.5)
    assert m['roc_auc'] is None and m['average_precision'] is None


def test_threshold_ties_do_not_inflate_false_alarms():
    t=normal_threshold([0,1,1,1],.99)
    assert t==1 and detection_metrics([0]*4,[0,1,1,1],t)['fp']==0


def test_raw_dataset_and_split_protocol():
    p=load_protocol()
    runs=read_runs(ROOT/p['dataset'],p)
    assert len(runs)==19 and len(FEATURE_NAMES)==24
    ids={r['run_id'] for r in runs}
    assert ids==set(['T1','T2','T3']+list(p['fault_intervals_1based_inclusive']))
    for r in runs:
        parts=segments_for_run(r['run_id'],len(r['x']),p)
        roles={s for s,a,b in parts}
        assert not ('test' in roles and len(roles)>1)
        for i,(s,a,b) in enumerate(parts):
            assert b-a>120
            for ss,aa,bb in parts[i+1:]:
                assert max(a,aa)>=min(b,bb)
                if s!=ss:assert max(aa-b,a-bb)>=120


def test_prepared_partitions_are_disjoint_and_uncorrupted():
    folder=ROOT/'artifacts/data_v1'
    if not folder.exists():pytest.skip('run data preparation first')
    import json
    manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['missing_setpoints']
    for name,h in manifest['artifact_sha256'].items():assert sha256(folder/name)==h
    sets={}
    for split in ('train','validation','test'):
        d=load_partition(folder/f'{split}.npz')
        assert np.isfinite(d['causal']).all() and d['x'].shape[1]==24
        assert d['causal'].shape[1]==144
        assert (d['y']<=d['fault_target']).all()
        sets[split]=set(zip(d['run_id'],d['second']))
    assert not sets['train'] & sets['validation']
    assert not sets['train'] & sets['test']
    assert not sets['validation'] & sets['test']


def test_training_runner_never_opens_test_partition():
    from industrial_ad import run_baselines
    source=inspect.getsource(run_baselines.run)
    assert "load_partition(data_dir/'test.npz'" not in source
    assert "load_partition(data_dir/'validation.npz'" in source


def test_lof_novelty_score_direction():
    from sklearn.neighbors import LocalOutlierFactor
    train=np.random.default_rng(1).normal(0,.1,size=(100,2))
    model=LocalOutlierFactor(n_neighbors=10,novelty=True).fit(train)
    scores=-model.score_samples(np.array([[0.,0.],[10.,10.]]))
    assert scores[1]>scores[0]


def test_budget_sampling_retains_normals_and_does_not_use_validation():
    from industrial_ad.run_extensions import budget_indices
    n=360
    toy=dict(y=np.r_[np.zeros(60,dtype=int),np.ones(300,dtype=int)],
             fault=np.r_[np.zeros(60,dtype=int),np.repeat(np.arange(1,7),50)],
             segment_id=np.array(['training']*n))
    ids=budget_indices(toy,.1,42)
    assert len(ids)==90 and np.array_equal(ids[:60],np.arange(60))
    for fault in range(1,7):assert (toy['fault'][ids]==fault).sum()==5
    np.testing.assert_array_equal(ids,budget_indices(toy,.1,42))
    assert np.all((ids>=0)&(ids<n)) and len(np.unique(ids))==len(ids)

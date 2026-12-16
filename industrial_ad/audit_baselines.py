"""重载16个已保存模型核对概率/异常分数和指标，不重新训练，不读取最终测试。"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import ROOT, sha256, write_json
from .features import load_partition
from .metrics import detection_metrics, normal_threshold


def audit(data, run):
    completion=json.loads((run/'completion.json').read_text())
    for name,h in completion['output_sha256'].items():
        if sha256(run/name)!=h:raise AssertionError(f'Artifact changed: {name}')
    protocol=json.loads((run/'protocol.json').read_text())
    val=load_partition(data/'validation.npz',protocol['common_segment_warmup_seconds'])
    train=load_partition(data/'train.npz',protocol['common_segment_warmup_seconds'])
    table=pd.read_csv(run/'validation_metrics.csv')
    scaler=joblib.load(run/'models/normal_scaler.joblib')
    normal=train['x'][train['run_id']=='T1']
    np.testing.assert_allclose(scaler.mean_,normal.mean(0),rtol=0,atol=1e-12)
    assert scaler.n_samples_seen_==len(normal)
    cases=[]
    with threadpool_limits(limits=protocol['cpu_threads']):
        xv=scaler.transform(val['x'])
        for row in table.to_dict('records'):
            name,seed=row['model'],int(row['seed'])
            if name=='pca95':
                model=joblib.load(run/'models/pca95.joblib')
                score=((xv-model.inverse_transform(model.transform(xv)))**2).mean(1)
            elif name.startswith('lof'):
                model=joblib.load(run/f'models/{name}.joblib')
                assert model.novelty
                score=-model.score_samples(xv)
            else:
                model=XGBClassifier(n_jobs=protocol['cpu_threads'])
                model.load_model(run/f'models/{name}_seed{seed}.json')
                key='causal' if '_causal_' in name else 'x'
                score=model.predict_proba(val[key])[:,1]
            with np.load(run/'scores'/f'{name}_seed{seed}.npz') as saved:
                np.testing.assert_allclose(score,saved['score'],rtol=1e-12,atol=1e-12)
                assert float(saved['threshold'])==row['threshold'] or np.isclose(float(saved['threshold']),row['threshold'],rtol=1e-14)
            if name.startswith(('pca','lof')):
                threshold=normal_threshold(score[val['run_id']=='T2'],protocol['normal_quantile'])
            else:threshold=protocol['supervised_threshold']
            actual=detection_metrics(val['y'],score,threshold)
            for field in ['accuracy','precision','recall','f1','fpr','roc_auc','average_precision','tn','fp','fn','tp']:
                np.testing.assert_allclose(actual[field],row[field],rtol=1e-12,atol=1e-12)
            cases.append(dict(model=name,seed=seed,score_and_metrics_match=True))
    result=dict(date='2026-12-10',models_reloaded=len(cases),cases=cases,
        scaler_training_rows=len(normal),normal_only_scaler_verified=True,
        validation_rows=len(val['y']),final_test_read=False,completion_manifest_verified=True)
    target=run/'audit.json'
    if target.exists():raise FileExistsError(target)
    write_json(target,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--run',type=Path,default=ROOT/'runs/baseline_v2')
    a=p.parse_args();audit(a.data,a.run)

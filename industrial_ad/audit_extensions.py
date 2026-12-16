import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import ROOT, sha256, write_json
from .features import load_partition
from .metrics import detection_metrics
from .run_extensions import budget_indices, classification_metrics


def audit(data,baseline,out):
    done=json.loads((out/'completion.json').read_text())
    for name,h in done['output_sha256'].items():assert sha256(out/name)==h,name
    settings=json.loads((out/'pre_run_lock.json').read_text())
    protocol=json.loads((baseline/'protocol.json').read_text())
    train=load_partition(data/'train.npz');val=load_partition(data/'validation.npz')
    table=pd.read_csv(out/'label_budget_validation.csv')
    base_kind=settings['binary_reference'][4:].rsplit('_',1)[0]
    key='causal' if base_kind=='causal' else 'x'
    checked,references=0,0
    with threadpool_limits(limits=protocol['cpu_threads']):
        for row in table.to_dict('records'):
            frac,seed=float(row['fraction']),int(row['seed'])
            with np.load(out/'subsets'/f'budget{frac}_seed{seed}.npz') as d:ids=d['indices']
            expected=np.arange(len(train['y'])) if frac==1 else budget_indices(train,frac,seed)
            np.testing.assert_array_equal(ids,expected)
            assert int((train['y'][ids]==0).sum())==row['normal_labels']
            assert int(train['y'][ids].sum())==row['anomaly_labels']
            name=f'budget{frac}_{row["weighting"]}_seed{seed}'
            if frac==1:
                with np.load(baseline/'scores'/f'xgb_{base_kind}_{row["weighting"]}_seed{seed}.npz') as d:score=d['score']
                references+=1
            else:
                model=XGBClassifier(n_jobs=protocol['cpu_threads'])
                model.load_model(out/'models'/f'{name}.json')
                score=model.predict_proba(val[key])[:,1];checked+=1
            with np.load(out/'scores'/f'{name}.npz') as d:np.testing.assert_allclose(score,d['score'],rtol=0,atol=0)
            actual=detection_metrics(val['y'],score,.5)
            for field in ['accuracy','precision','recall','f1','fpr','roc_auc','average_precision']:
                np.testing.assert_allclose(actual[field],row[field],rtol=1e-12,atol=1e-12)
        cls=pd.read_csv(out/'fault_diagnosis_validation.csv')
        for feature in settings['multiclass_features']:
            for seed in protocol['seeds']:
                name=f'fault_{feature}_seed{seed}'
                model=XGBClassifier(n_jobs=protocol['cpu_threads'])
                model.load_model(out/'models'/f'{name}.json')
                probability=model.predict_proba(val['x' if feature=='raw' else 'causal'])
                with np.load(out/'scores'/f'{name}.npz') as d:
                    np.testing.assert_array_equal(probability,d['probability'])
                    cascade=d['cascade']
                fault_pred=probability.argmax(1)+1
                with np.load(baseline/'scores'/f'{settings["binary_reference"]}_seed{seed}.npz') as d:
                    expected=np.where(d['score']>.5,fault_pred,0)
                np.testing.assert_array_equal(cascade,expected)
                m=val['y']==1
                for scope,y,pred,labels in [('true_anomalies_conditional',val['fault'][m],fault_pred[m],range(1,7)),
                    ('end_to_end_7class',val['fault_target'],cascade,range(7))]:
                    values=classification_metrics(y,pred,list(labels))
                    row=cls[(cls.feature==feature)&(cls.seed==seed)&(cls.scope==scope)].iloc[0]
                    for field in ['accuracy','macro_precision','macro_recall','macro_f1']:
                        np.testing.assert_allclose(values[field],row[field],rtol=1e-12,atol=1e-12)
                checked+=1
    assert checked==24 and references==6
    target=out/'audit.json'
    if target.exists():raise FileExistsError(target)
    write_json(target,dict(new_models_reloaded=checked,reference_scores_checked=references,
        subset_indices_and_metrics_verified=True,completion_manifest_verified=True,final_test_read=False))
    print('Verified: 24 saved models, 6 reference outputs, exact subsets, metrics and cascade; no final test prediction.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/baseline_v2')
    p.add_argument('--out',type=Path,default=ROOT/'runs/extensions_v1')
    a=p.parse_args();audit(a.data,a.baseline,a.out)

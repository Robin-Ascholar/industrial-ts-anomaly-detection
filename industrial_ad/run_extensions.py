"""开发集扩展：异常标签预算/不平衡，以及六分类和检测→诊断整链路。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import ROOT, sha256, write_json
from .features import load_partition
from .metrics import detection_metrics


def budget_indices(train, fraction, seed, block_size=120):
    """保持全部正常标注；每类异常按训练内连续块抽取指定标注预算。"""
    if not 0 < fraction <= 1:raise ValueError(fraction)
    rng=np.random.default_rng(seed)
    selected=[np.flatnonzero(train['y']==0)]
    for fault in range(1,7):
        ids=np.flatnonzero((train['y']==1)&(train['fault']==fault))
        cuts=np.flatnonzero((np.diff(ids)!=1) | (train['segment_id'][ids[1:]]!=train['segment_id'][ids[:-1]]))+1
        blocks=[event[a:a+block_size] for event in np.split(ids,cuts)
                for a in range(0,len(event),block_size)]
        target=max(1,int(len(ids)*fraction))
        chosen=np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])[:target]
        selected.append(chosen)
    return np.sort(np.concatenate(selected))


def classification_metrics(y,pred,labels):
    return dict(accuracy=float(accuracy_score(y,pred)),
                macro_precision=float(precision_score(y,pred,labels=labels,average='macro',zero_division=0)),
                macro_recall=float(recall_score(y,pred,labels=labels,average='macro',zero_division=0)),
                macro_f1=float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),n=len(y))


def run(data,baseline,out):
    if out.exists():raise FileExistsError(out)
    protocol=json.loads((baseline/'protocol.json').read_text())
    if json.loads((baseline/'completion.json').read_text())['test_evaluated']:raise ValueError('Unexpected test use')
    for name,h in json.loads((baseline/'completion.json').read_text())['output_sha256'].items():
        if sha256(baseline/name)!=h:raise ValueError(f'Baseline artifact modified: {name}')
    settings=dict(date='2026-12-10',scope='validation only',fractions=[1.0,0.3,0.1,0.03],
        budget_sampling='Training positives only, per-fault contiguous blocks <=120s shuffled with seed; final block truncated to exact floor budget. All normal labels retained. Full feature streams may provide past covariates: this studies label scarcity, not removal of sensor observations.',
        multiclass_features=['raw','causal'],multiclass_selection='mean conditional six-class validation macro-F1; tie by feature name',
        multiclass_weights='unweighted; no additional tuning',seeds=protocol['seeds'],
        binary_reference=json.loads((baseline/'selection.json').read_text())['supervised'],
        sources={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'industrial_ad/features.py',baseline/'completion.json',data/'manifest.json']})
    out.mkdir(parents=True);(out/'models').mkdir();(out/'scores').mkdir();(out/'subsets').mkdir()
    write_json(out/'pre_run_lock.json',settings)
    train=load_partition(data/'train.npz');val=load_partition(data/'validation.npz')
    base_kind=settings['binary_reference'][4:].rsplit('_',1)[0]
    key='causal' if base_kind=='causal' else 'x'
    original=pd.read_csv(baseline/'validation_metrics.csv')
    budget_rows,per_fault,class_counts=[],[],[]
    with threadpool_limits(limits=protocol['cpu_threads']):
        for fraction in settings['fractions']:
            for seed in protocol['seeds']:
                ids=np.arange(len(train['y'])) if fraction==1 else budget_indices(train,fraction,seed)
                np.savez_compressed(out/'subsets'/f'budget{fraction}_seed{seed}.npz',indices=ids)
                y=train['y'][ids]
                n0,n1=int((y==0).sum()),int(y.sum())
                for fault in range(1,7):
                    class_counts.append(dict(fraction=fraction,seed=seed,fault=fault,
                        count=int(((y==1)&(train['fault'][ids]==fault)).sum())))
                for weighting in ['unweighted','balanced']:
                    model_name=f'xgb_{base_kind}_{weighting}'
                    name=f'budget{fraction}_{weighting}_seed{seed}'
                    weight=n0/n1 if weighting=='balanced' else 1.
                    if fraction==1:
                        saved=np.load(baseline/'scores'/f'{model_name}_seed{seed}.npz')
                        score=saved['score'];saved.close()
                        fit=float(original[(original.model==model_name)&(original.seed==seed)].fit_seconds.iloc[0])
                    else:
                        model=XGBClassifier(**protocol['xgboost'],n_jobs=protocol['cpu_threads'],random_state=seed,scale_pos_weight=weight)
                        start=time.perf_counter();model.fit(train[key][ids],y);fit=time.perf_counter()-start
                        score=model.predict_proba(val[key])[:,1]
                        model.save_model(out/'models'/f'{name}.json')
                    np.savez_compressed(out/'scores'/f'{name}.npz',score=score)
                    budget_rows.append(dict(fraction=fraction,seed=seed,weighting=weighting,normal_labels=n0,
                        anomaly_labels=n1,normal_to_anomaly_ratio=n0/n1,scale_pos_weight=weight,
                        fit_seconds=fit,reused_baseline=bool(fraction==1),
                        **detection_metrics(val['y'],score,protocol['supervised_threshold'])))
                    for fault in range(1,7):
                        m=(val['y']==1)&(val['fault']==fault)
                        per_fault.append(dict(fraction=fraction,seed=seed,weighting=weighting,fault=fault,
                            recall=float((score[m]>.5).mean()),anomalies=int(m.sum())))
                    print(f'{name}: F1={budget_rows[-1]["f1"]:.4f}, FPR={budget_rows[-1]["fpr"]:.4f}',flush=True)
        pd.DataFrame(budget_rows).to_csv(out/'label_budget_validation.csv',index=False)
        pd.DataFrame(per_fault).to_csv(out/'label_budget_per_fault.csv',index=False)
        pd.DataFrame(class_counts).to_csv(out/'label_budget_class_counts.csv',index=False)
        # Six-class diagnosis: true-anomaly evaluation and full seven-class cascade are both retained.
        train_anomaly=train['y']==1;val_anomaly=val['y']==1
        cls_rows,cls_recall=[],[]
        for feature in settings['multiclass_features']:
            key='x' if feature=='raw' else 'causal'
            for seed in protocol['seeds']:
                name=f'fault_{feature}_seed{seed}'
                params={**protocol['xgboost'],'objective':'multi:softprob','eval_metric':'mlogloss','num_class':6}
                model=XGBClassifier(**params,n_jobs=protocol['cpu_threads'],random_state=seed)
                start=time.perf_counter();model.fit(train[key][train_anomaly],train['fault'][train_anomaly]-1);fit=time.perf_counter()-start
                probability=model.predict_proba(val[key]);fault_pred=probability.argmax(1)+1
                with np.load(baseline/'scores'/f'{settings["binary_reference"]}_seed{seed}.npz') as d:
                    binary_score=d['score']
                cascade=np.where(binary_score>.5,fault_pred,0)
                for scope,y,pred,labels in [
                    ('true_anomalies_conditional',val['fault'][val_anomaly],fault_pred[val_anomaly],list(range(1,7))),
                    ('end_to_end_7class',val['fault_target'],cascade,list(range(7)))]:
                    cls_rows.append(dict(feature=feature,seed=seed,scope=scope,fit_seconds=fit,
                        **classification_metrics(y,pred,labels)))
                    matrix=confusion_matrix(y,pred,labels=labels)
                    pd.DataFrame(matrix,index=labels,columns=labels).to_csv(out/f'{name}_{scope}_confusion.csv')
                    for fault,label in enumerate(labels):
                        cls_recall.append(dict(feature=feature,seed=seed,scope=scope,label=label,
                            count=int(matrix[fault].sum()),recall=float(matrix[fault,fault]/matrix[fault].sum()) if matrix[fault].sum() else None))
                np.savez_compressed(out/'scores'/f'{name}.npz',probability=probability,cascade=cascade)
                model.save_model(out/'models'/f'{name}.json')
                print(f'{name}: conditional macro-F1={cls_rows[-2]["macro_f1"]:.4f}, cascade macro-F1={cls_rows[-1]["macro_f1"]:.4f}',flush=True)
    frame=pd.DataFrame(cls_rows)
    frame.to_csv(out/'fault_diagnosis_validation.csv',index=False)
    pd.DataFrame(cls_recall).to_csv(out/'fault_diagnosis_recall.csv',index=False)
    means=frame[frame.scope=='true_anomalies_conditional'].groupby('feature').macro_f1.mean()
    winner=means.reset_index().sort_values(['macro_f1','feature'],ascending=[False,True]).iloc[0].feature
    write_json(out/'selection.json',dict(multiclass_feature=str(winner),scope='validation only'))
    write_json(out/'completion.json',dict(date='2026-12-10',status='validation_only',test_evaluated=False,
        new_model_fits=24,reused_baseline_evaluations=6,independent_data_splits=1,
        output_sha256={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/baseline_v2')
    p.add_argument('--out',type=Path,default=ROOT/'runs/extensions_v1')
    a=p.parse_args();run(a.data,a.baseline,a.out)

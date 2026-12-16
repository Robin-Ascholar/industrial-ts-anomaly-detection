"""先做训练/验证实验，故意不提供读取最终测试集的入口。"""
import argparse
import importlib.metadata
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits
from xgboost import XGBClassifier

from .common import ROOT, load_protocol, sha256, write_json
from .features import load_partition
from .metrics import detection_metrics, normal_threshold


def run(data_dir, output):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    protocol = load_protocol()
    version = tuple(int(v) for v in importlib.metadata.version('threadpoolctl').split('.')[:2])
    if version < (3,5):
        raise RuntimeError('threadpoolctl>=3.5 required: older versions may fail to discover this NumPy BLAS library')
    from json import loads
    manifest = loads((data_dir / 'manifest.json').read_text())
    for name, expected in manifest['artifact_sha256'].items():
        if sha256(data_dir / name) != expected:
            raise ValueError(f'Data artifact changed: {name}')
    if sha256(ROOT / 'configs/protocol_v1.json') != manifest['source_sha256']['configs/protocol_v1.json']:
        raise ValueError('Protocol changed since preparation')
    output.mkdir(parents=True)
    (output / 'models').mkdir()
    (output / 'scores').mkdir()
    write_json(output / 'protocol.json', protocol)
    # Lock candidates before loading validation scores. Never load test.npz here.
    write_json(output / 'pre_run_lock.json', dict(
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT/'industrial_ad').glob('*.py'))},
        data_manifest_sha256=sha256(data_dir/'manifest.json'), protocol=protocol,
        scope='training and validation only; not final test results'))
    train = load_partition(data_dir/'train.npz', protocol['common_segment_warmup_seconds'])
    val = load_partition(data_dir/'validation.npz', protocol['common_segment_warmup_seconds'])
    normal_train = train['run_id'] == 'T1'
    calibration = val['run_id'] == 'T2'
    assert not train['y'][normal_train].any() and not val['y'][calibration].any()
    for split, part in [('train', train), ('validation', val)]:
        counts = pd.DataFrame({k: part[k] for k in ['run_id','segment_id','y','fault_target']})
        counts.groupby(['run_id','y','fault_target']).size().rename('count').reset_index().to_csv(output/f'{split}_counts.csv',index=False)
    rows, per_fault, per_run = [], [], []

    def record(name, seed, score, threshold, fit_seconds, score_seconds, extra):
        common = dict(model=name, seed=seed, fit_seconds=fit_seconds, score_seconds=score_seconds, **extra)
        rows.append(dict(**common, **detection_metrics(val['y'], score, threshold)))
        # Label uncertainty analysis, never used for model/threshold selection.
        rows[-1]['evo_f1_sensitivity'] = detection_metrics(val['y_evo'], score, threshold)['f1']
        for fault in range(1,7):
            mask = (val['fault'] == fault) & (val['y'] == 1)
            per_fault.append(dict(model=name, seed=seed, fault=fault, anomalies=int(mask.sum()),
                                  recall=float((score[mask] > threshold).mean()) if mask.any() else None))
        for run_id in sorted(set(val['run_id'])):
            mask = val['run_id'] == run_id
            per_run.append(dict(model=name, seed=seed, run_id=str(run_id),
                                **detection_metrics(val['y'][mask],score[mask],threshold)))
        np.savez_compressed(output/'scores'/f'{name}_seed{seed}.npz',score=score,threshold=threshold)
        pd.DataFrame(rows).to_csv(output/'validation_metrics.csv',index=False)
        pd.DataFrame(per_fault).to_csv(output/'per_fault_validation.csv',index=False)
        pd.DataFrame(per_run).to_csv(output/'per_run_validation.csv',index=False)
        print(f'{name} seed={seed}: F1={rows[-1]["f1"]:.4f} Recall={rows[-1]["recall"]:.4f} FPR={rows[-1]["fpr"]:.4f} fit={fit_seconds:.2f}s',flush=True)

    threads = protocol['cpu_threads']
    with threadpool_limits(limits=threads):
        start = time.perf_counter()
        scaler = StandardScaler().fit(train['x'][normal_train])
        xt = scaler.transform(train['x'][normal_train])
        xv = scaler.transform(val['x'])
        scaling_seconds = time.perf_counter()-start
        joblib.dump(scaler,output/'models/normal_scaler.joblib')
        pca = PCA(n_components=0.95,svd_solver='full')
        start = time.perf_counter(); pca.fit(xt); fit = time.perf_counter()-start
        start = time.perf_counter()
        score = np.mean((xv-pca.inverse_transform(pca.transform(xv)))**2,axis=1)
        elapsed = time.perf_counter()-start
        threshold = normal_threshold(score[calibration], protocol['normal_quantile'])
        joblib.dump(pca,output/'models/pca95.joblib')
        record('pca95',-1,score,threshold,fit,elapsed,dict(components=int(pca.n_components_),scaling_seconds=scaling_seconds))
        for k in protocol['lof_neighbors']:
            model = LocalOutlierFactor(n_neighbors=k,novelty=True,n_jobs=threads,algorithm='brute')
            start = time.perf_counter(); model.fit(xt); fit = time.perf_counter()-start
            start = time.perf_counter(); score = -model.score_samples(xv); elapsed=time.perf_counter()-start
            threshold = normal_threshold(score[calibration],protocol['normal_quantile'])
            joblib.dump(model,output/f'models/lof{k}.joblib')
            record(f'lof{k}',-1,score,threshold,fit,elapsed,dict(scaling_seconds=scaling_seconds))
        for name in protocol['supervised_candidates']:
            key = 'causal' if name.startswith('causal') else 'x'
            # Prevent accidental suffix matching of "unweighted" as "weighted".
            weight = float((train['y']==0).sum()/(train['y']==1).sum()) if name.endswith('_balanced') else 1.0
            for seed in protocol['seeds']:
                model = XGBClassifier(**protocol['xgboost'],n_jobs=threads,random_state=seed,scale_pos_weight=weight)
                start=time.perf_counter(); model.fit(train[key],train['y']); fit=time.perf_counter()-start
                start=time.perf_counter(); score=model.predict_proba(val[key])[:,1]; elapsed=time.perf_counter()-start
                model.save_model(output/f'models/xgb_{name}_seed{seed}.json')
                record(f'xgb_{name}',seed,score,protocol['supervised_threshold'],fit,elapsed,
                       dict(features=train[key].shape[1],scale_pos_weight=weight))
        pools = threadpool_info()
        if any(p['num_threads'] != threads for p in pools):
            raise RuntimeError(f'Thread budget not respected: {pools}')
    results = pd.DataFrame(rows)
    means=results.groupby('model')[['accuracy','precision','recall','f1','fpr','roc_auc','average_precision','fit_seconds','score_seconds']].mean()
    means.to_csv(output/'validation_mean.csv')
    xgb=means.loc[means.index.str.startswith('xgb_')].reset_index().sort_values(['f1','fpr','model'],ascending=[False,True,True]).iloc[0]['model']
    # LOF hyperparameters use normal validation only, not anomaly labels.
    lof=[]
    for k in protocol['lof_neighbors']:
        name=f'lof{k}'
        with np.load(output/'scores'/f'{name}_seed-1.npz') as f:
            fpr=float((f['score'][calibration] > float(f['threshold'])).mean())
        lof.append((fpr,abs(k-20),k,name))
    selected=dict(supervised=str(xgb),unsupervised=['pca95',min(lof)[-1]],
                  note='Validation selection only. Three seeds share one split. Final test untouched. LOF selection uses only T2 false alarms.')
    write_json(output/'selection.json',selected)
    versions={name:importlib.metadata.version(name) for name in
              ['numpy','pandas','scipy','scikit-learn','xgboost-cpu','matplotlib','joblib','threadpoolctl']}
    write_json(output/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),
                versions=versions,cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                threadpool_observed=pools,cpu_threads=threads,timing='Single fit per seed, no repeated timing; in-memory fit and score, not end-to-end I/O or peak RAM.'))
    write_json(output/'completion.json',dict(date='2026-12-10',status='validation_only',
        fits=len(rows),test_evaluated=False,selection=selected,
        output_sha256={str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file()}))
    print('\nValidation means:\n'+means.to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/baseline_v2')
    args=parser.parse_args()
    run(args.data,args.output)

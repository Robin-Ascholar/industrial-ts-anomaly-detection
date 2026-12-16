"""固定其他设置，仅删除第24个PT417变量；不调用CVA，不看最终测试。"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import ROOT,sha256,write_json
from .features import load_partition
from .metrics import detection_metrics,normal_threshold


def causal23(features):
    return features.reshape(len(features),6,24)[:,:,:23].reshape(len(features),138)


def run(data,baseline,out):
    if out.exists():raise FileExistsError(out)
    protocol=json.loads((baseline/'protocol.json').read_text())
    done=json.loads((baseline/'completion.json').read_text())
    for name,h in done['output_sha256'].items():assert sha256(baseline/name)==h,name
    out.mkdir(parents=True);(out/'models').mkdir();(out/'scores').mkdir()
    write_json(out/'pre_run_lock.json',dict(date='2026-12-10',main='first23 vs all24',
        controls='PCA95, LOF20, XGB raw and causal unweighted; same hyperparameters, labels, split and thresholds as corresponding baseline',
        seeds=protocol['seeds'],scope='validation only',
        source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),data/'manifest.json',baseline/'completion.json']}))
    tr=load_partition(data/'train.npz');val=load_partition(data/'validation.npz')
    tn=tr['run_id']=='T1';cn=val['run_id']=='T2'
    baseline_table=pd.read_csv(baseline/'validation_metrics.csv')
    rows,recalls=[],[]

    def record(model,dimensions,seed,score,threshold,fit,reused):
        rows.append(dict(model=model,dimensions=dimensions,seed=seed,fit_seconds=fit,reused=reused,
            **detection_metrics(val['y'],score,threshold)))
        for fault in range(1,7):
            m=(val['y']==1)&(val['fault']==fault)
            recalls.append(dict(model=model,dimensions=dimensions,seed=seed,fault=fault,
                recall=float((score[m]>threshold).mean()),anomalies=int(m.sum())))
        np.savez_compressed(out/'scores'/f'{model}_d{dimensions}_seed{seed}.npz',score=score,threshold=threshold)
        print(model,dimensions,seed,'F1',rows[-1]['f1'],'Recall',rows[-1]['recall'],flush=True)

    with threadpool_limits(limits=protocol['cpu_threads']):
        scaler=StandardScaler().fit(tr['x'][tn,:23]);xt=scaler.transform(tr['x'][tn,:23]);xv=scaler.transform(val['x'][:,:23])
        joblib.dump(scaler,out/'models/scaler23.joblib')
        pca=PCA(n_components=.95,svd_solver='full');start=time.perf_counter();pca.fit(xt);fit=time.perf_counter()-start
        score=((xv-pca.inverse_transform(pca.transform(xv)))**2).mean(1)
        record('pca95',23,-1,score,normal_threshold(score[cn]),fit,False);joblib.dump(pca,out/'models/pca95_d23.joblib')
        lof=LocalOutlierFactor(n_neighbors=20,novelty=True,algorithm='brute',n_jobs=4)
        start=time.perf_counter();lof.fit(xt);fit=time.perf_counter()-start;score=-lof.score_samples(xv)
        record('lof20',23,-1,score,normal_threshold(score[cn]),fit,False);joblib.dump(lof,out/'models/lof20_d23.joblib')
        for kind in ['raw','causal']:
            tx,vx=(tr['x'][:,:23],val['x'][:,:23]) if kind=='raw' else (causal23(tr['causal']),causal23(val['causal']))
            for seed in protocol['seeds']:
                name=f'xgb_{kind}_unweighted'
                model=XGBClassifier(**protocol['xgboost'],n_jobs=4,random_state=seed,scale_pos_weight=1.)
                start=time.perf_counter();model.fit(tx,tr['y']);fit=time.perf_counter()-start
                score=model.predict_proba(vx)[:,1]
                record(name,23,seed,score,.5,fit,False);model.save_model(out/'models'/f'{name}_d23_seed{seed}.json')
        for model in ['pca95','lof20','xgb_raw_unweighted','xgb_causal_unweighted']:
            subset=baseline_table[baseline_table.model==model]
            for row in subset.to_dict('records'):
                seed=int(row['seed'])
                with np.load(baseline/'scores'/f'{model}_seed{seed}.npz') as d:score,threshold=d['score'],float(d['threshold'])
                record(model,24,seed,score,threshold,row['fit_seconds'],True)
    pd.DataFrame(rows).to_csv(out/'validation_metrics.csv',index=False)
    pd.DataFrame(recalls).to_csv(out/'per_fault.csv',index=False)
    pd.DataFrame(rows).groupby(['model','dimensions'])[['f1','recall','fpr','fit_seconds']].mean().to_csv(out/'validation_mean.csv')
    write_json(out/'completion.json',dict(date='2026-12-10',new_fits=8,reused_evaluations=8,test_evaluated=False,
        output_sha256={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/baseline_v2');p.add_argument('--out',type=Path,default=ROOT/'runs/sensor_v1')
    a=p.parse_args();run(a.data,a.baseline,a.out)

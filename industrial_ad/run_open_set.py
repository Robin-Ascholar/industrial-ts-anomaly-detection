import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import confusion_matrix,f1_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import ROOT,sha256,write_json
from .features import load_partition
from .metrics import detection_metrics,normal_threshold


def minimum_distance(x,means,precision):
    return np.min(np.stack([np.einsum('ij,jk,ik->i',x-m,precision,x-m)/x.shape[1] for m in means]),axis=0)


def run(data,baseline,out):
    if out.exists():raise FileExistsError(out)
    config_path=ROOT/'configs/open_set_v1.json';config=json.loads(config_path.read_text())
    protocol=json.loads((baseline/'protocol.json').read_text())
    done=json.loads((baseline/'completion.json').read_text())
    for name,h in done['output_sha256'].items():assert sha256(baseline/name)==h,name
    out.mkdir(parents=True);(out/'models').mkdir();(out/'scores').mkdir()
    write_json(out/'pre_run_lock.json',dict(config=config,source_sha256={str(p.relative_to(ROOT)):sha256(p)
        for p in [config_path,Path(__file__),baseline/'completion.json',data/'manifest.json']}))
    tr=load_partition(data/'train.npz');val=load_partition(data/'validation.npz')
    train_mask=tr['fault']!=6;train_anomaly=train_mask&(tr['y']==1)
    assert not np.any(tr['fault'][train_mask]==6)
    known=(val['y']==1)&np.isin(val['fault'],range(1,6));unknown=(val['y']==1)&(val['fault']==6)
    normal=val['y']==0;truth=np.where(unknown,99,val['fault_target'])
    normal_scaler=joblib.load(baseline/'models/normal_scaler.joblib')
    xt=normal_scaler.transform(tr['x']);xv=normal_scaler.transform(val['x'])
    with np.load(baseline/'scores/pca95_seed-1.npz') as d:
        gate_score=d['score'];gate_threshold=float(d['threshold'])
    gate=gate_score>gate_threshold
    write_json(out/'excluded_rows.json',dict(train_excluded=int((~train_mask).sum()),
        train_used=int(train_mask.sum()),known_train_anomalies=int(train_anomaly.sum()),
        known_calibration_anomalies=int(known.sum()),unknown_excluded_from_fitting_and_calibration=True,
        normal_reference='T1',normal_calibration='T2',unknown_output='99 means unknown, not a predicted Fault6 identity'))
    rows,detection,calibrations=[],[],[]
    with threadpool_limits(limits=4):
        means=np.stack([xt[(tr['fault']==f)&train_anomaly].mean(0) for f in range(1,6)])
        residual=xt[train_anomaly]-means[tr['fault'][train_anomaly]-1]
        covariance=LedoitWolf().fit(residual)
        distance=minimum_distance(xv,means,covariance.precision_)
        dthreshold=normal_threshold(distance[known],.95)
        joblib.dump(dict(means=means,precision=covariance.precision_,threshold=dthreshold),out/'models/known_distance.joblib')
        for seed in protocol['seeds']:
            binary=XGBClassifier(**protocol['xgboost'],random_state=seed,n_jobs=4)
            binary.fit(tr['x'][train_mask],tr['y'][train_mask]);bscore=binary.predict_proba(val['x'])[:,1]
            binary.save_model(out/'models'/f'known_binary_seed{seed}.json')
            detection.append(dict(model='known_only_binary',seed=seed,
                known_recall=float((bscore[known]>.5).mean()),unknown_recall=float((bscore[unknown]>.5).mean()),
                **detection_metrics(val['y'],bscore,.5)))
            params={**protocol['xgboost'],'objective':'multi:softprob','eval_metric':'mlogloss','num_class':5}
            model=XGBClassifier(**params,random_state=seed,n_jobs=4)
            model.fit(tr['x'][train_anomaly],tr['fault'][train_anomaly]-1)
            probability=model.predict_proba(val['x']);pred=probability.argmax(1)+1
            novelty=1-probability.max(1);mthreshold=normal_threshold(novelty[known],.95)
            model.save_model(out/'models'/f'known5_seed{seed}.json')
            calibrations.append(dict(seed=seed,msp_threshold=mthreshold,distance_threshold=dthreshold))
            # Thresholds are fixed using known classes before computing unknown metrics.
            write_json(out/'calibration.json',calibrations)
            arrays=dict(binary_score=bscore,probability=probability,distance=distance,msp_novelty=novelty)
            for name,score,threshold in [('msp',novelty,mthreshold),('distance',distance,dthreshold)]:
                rejected=gate&(score>threshold)
                output=np.where(gate,np.where(rejected,99,pred),0)
                rows.append(dict(method=name,seed=seed,threshold=threshold,
                    known_detection_recall=float(gate[known].mean()),unknown_detection_recall=float(gate[unknown].mean()),
                    unknown_rejection_recall=float(rejected[unknown].mean()),
                    known_false_unknown_rate=float(rejected[known].mean()),normal_alarm_rate=float(gate[normal].mean()),
                    unknown_precision=float(unknown[rejected].mean()) if rejected.any() else 0.,
                    end_to_end_macro_f1=float(f1_score(truth,output,labels=[0,1,2,3,4,5,99],average='macro',zero_division=0))))
                matrix=confusion_matrix(truth,output,labels=[0,1,2,3,4,5,99])
                pd.DataFrame(matrix,index=[0,1,2,3,4,5,99],columns=[0,1,2,3,4,5,99]).to_csv(out/f'{name}_seed{seed}_confusion.csv')
                arrays[name+'_output']=output
            np.savez_compressed(out/'scores'/f'seed{seed}.npz',**arrays)
    detection.append(dict(model='normal_reference_PCA',seed=-1,known_recall=float(gate[known].mean()),
        unknown_recall=float(gate[unknown].mean()),**detection_metrics(val['y'],gate_score,gate_threshold)))
    pd.DataFrame(rows).to_csv(out/'open_set_validation.csv',index=False)
    pd.DataFrame(detection).to_csv(out/'detection_validation.csv',index=False)
    write_json(out/'completion.json',dict(new_supervised_fits=6,new_covariance_fit=1,reused_PCA_reference=True,
        test_evaluated=False,unknown_fault6_not_used_for_fitting_or_calibration=True,
        output_sha256={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}))
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(detection).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/baseline_v2');p.add_argument('--out',type=Path,default=ROOT/'runs/open_set_v1')
    a=p.parse_args();run(a.data,a.baseline,a.out)

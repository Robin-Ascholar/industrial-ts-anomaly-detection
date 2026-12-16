import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .common import ROOT,sha256,write_json
from .features import load_partition
from .metrics import detection_metrics,normal_threshold


def analyze(run,data,baseline):
    out=run/'analysis'
    if out.exists():raise FileExistsError(out)
    completed=json.loads((run/'completion.json').read_text())
    for name,h in completed['output_sha256'].items():assert sha256(run/name)==h,name
    out.mkdir()
    config=json.loads((run/'pre_run_lock.json').read_text())['config']
    with np.load(run/'validation_metadata.npz') as d:meta={k:d[k] for k in d.files}
    val=load_partition(data/'validation.npz')
    for key in meta:np.testing.assert_array_equal(meta[key],val[key])
    with np.load(run/'normalizer.npz') as d:mean,scale=d['mean'],d['scale']
    reference=joblib.load(baseline/'models/normal_scaler.joblib')
    np.testing.assert_allclose(mean,reference.mean_,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(scale,reference.scale_,rtol=1e-10,atol=1e-12)
    target=((val['x']-mean)/scale).astype(np.float32)
    calibration=val['run_id']=='T2'
    rows,by_fault,by_run,contributions=[],[],[],[]
    for record in json.loads((run/'training_records.json').read_text()):
        name,dimensions=record['name'],record['dimensions']
        with np.load(run/'scores'/f'{name}.npz') as d:
            expected=(d['prediction'].astype(np.float64)-target[:,:dimensions].astype(np.float64))**2
            np.testing.assert_array_equal(expected,d['squared_error'])
            score=expected.mean(1);np.testing.assert_array_equal(score,d['score'])
        threshold=normal_threshold(score[calibration])
        row={k:v for k,v in record.items() if k!='history'}
        row.update(detection_metrics(val['y'],score,threshold))
        row['evo_f1_sensitivity']=detection_metrics(val['y_evo'],score,threshold)['f1']
        rows.append(row)
        for fault in range(1,7):
            m=(val['fault']==fault)&(val['y']==1)
            by_fault.append(dict(name=name,fault=fault,anomalies=int(m.sum()),recall=float((score[m]>threshold).mean())))
        for rid in sorted(set(val['run_id'])):
            m=val['run_id']==rid
            by_run.append(dict(name=name,run_id=str(rid),**detection_metrics(val['y'][m],score[m],threshold)))
        normal_error=expected[calibration].mean(0)
        for j,error in enumerate(normal_error):
            contributions.append(dict(name=name,variable=j+1,normal_T2_MSE=float(error),
                fraction=float(error/normal_error.sum())))
    df=pd.DataFrame(rows)
    df.to_csv(out/'validation_metrics.csv',index=False)
    pd.DataFrame(by_fault).to_csv(out/'per_fault.csv',index=False)
    pd.DataFrame(by_run).to_csv(out/'per_run.csv',index=False)
    pd.DataFrame(contributions).to_csv(out/'normal_error_contributions.csv',index=False)
    means=df.groupby(['kind','length','dimensions'])[['precision','recall','f1','fpr','roc_auc','average_precision','normal_T2_full_mse','fit_seconds']].mean()
    means.to_csv(out/'validation_mean.csv')
    tf=df[df.kind.str.startswith('transformer')&(df.dimensions==24)]
    selected=int(tf.groupby('length').normal_T2_full_mse.mean().reset_index().sort_values(['normal_T2_full_mse','length']).iloc[0]['length'])
    write_json(out/'selection.json',dict(transformer24_window=selected,
        policy='lowest mean normal-only full-T2 MSE across seeds, not anomalous F1'))
    write_json(out/'audit.json',dict(saved_score_arrays_verified=len(rows),scaler_matches_baseline=True,
        metadata_alignment_verified=True,test_evaluated=False,
        analysis_sha256={p.name:sha256(p) for p in out.iterdir() if p.is_file()}))
    print(means.to_string())
    print('Transformer normal-MSE selected window:',selected)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=ROOT/'runs/temporal_v1')
    p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/baseline_v2')
    a=p.parse_args();analyze(a.run,a.data,a.baseline)

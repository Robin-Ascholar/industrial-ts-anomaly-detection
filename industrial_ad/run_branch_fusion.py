import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .common import ROOT,sha256,write_json
from .features import load_partition
from .metrics import detection_metrics,normal_threshold


def run(data,baseline,sensor,out):
    if out.exists():raise FileExistsError(out)
    config_path=ROOT/'configs/branch_fusion_v1.json'
    config=json.loads(config_path.read_text())
    out.mkdir(parents=True);(out/'scores').mkdir()
    sources=[config_path,Path(__file__),sensor/'completion.json',baseline/'completion.json',data/'manifest.json']
    write_json(out/'pre_run_lock.json',dict(config=config,source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources}))
    for folder in [baseline,sensor]:
        done=json.loads((folder/'completion.json').read_text())
        for name,h in done['output_sha256'].items():assert sha256(folder/name)==h,name
    val=load_partition(data/'validation.npz');normal=val['run_id']=='T2'
    scaler=joblib.load(baseline/'models/normal_scaler.joblib')
    pressure=np.abs((val['x'][:,23]-scaler.mean_[23])/scaler.scale_[23])
    pq=normal_threshold(pressure[normal]);scores={'pressure_only':pressure}
    calibration={'pressure_q99':pq}
    for model in ['pca95','lof20']:
        with np.load(sensor/'scores'/f'{model}_d23_seed-1.npz') as d:process=d['score']
        q=normal_threshold(process[normal])
        if min(q,pq)<=0:raise ValueError('Degenerate score normalization')
        fused=np.maximum(process/q,pressure/pq)
        scores[model+'_process_pressure']=fused
        calibration[model+'_process_q99']=q
    rows,per_fault=[],[]
    for name,score in scores.items():
        threshold=normal_threshold(score[normal])
        np.savez_compressed(out/'scores'/f'{name}.npz',score=score,threshold=threshold)
        rows.append(dict(model=name,**detection_metrics(val['y'],score,threshold)))
        for fault in range(1,7):
            m=(val['y']==1)&(val['fault']==fault)
            per_fault.append(dict(model=name,fault=fault,recall=float((score[m]>threshold).mean()),n=int(m.sum())))
        calibration[name+'_threshold']=threshold
    pd.DataFrame(rows).to_csv(out/'validation_metrics.csv',index=False)
    pd.DataFrame(per_fault).to_csv(out/'per_fault.csv',index=False)
    write_json(out/'calibration.json',calibration)
    write_json(out/'completion.json',dict(new_model_fits=0,calibration_only=True,test_evaluated=False,
        output_sha256={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--baseline',type=Path,default=ROOT/'runs/baseline_v2')
    p.add_argument('--sensor',type=Path,default=ROOT/'runs/sensor_v1');p.add_argument('--out',type=Path,default=ROOT/'runs/branch_v1')
    a=p.parse_args();run(a.data,a.baseline,a.sensor,a.out)

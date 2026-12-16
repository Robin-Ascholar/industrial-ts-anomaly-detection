import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .common import ROOT,sha256,write_json
from .features import load_partition
from .metrics import detection_metrics,normal_threshold
from .run_open_set import minimum_distance
from .run_sensor_ablation import causal23


def verify_manifest(folder):
    done=json.loads((folder/'completion.json').read_text())
    for name,h in done['output_sha256'].items():assert sha256(folder/name)==h,name


def audit():
    base=ROOT/'runs/baseline_v2';sensor=ROOT/'runs/sensor_v1';branch=ROOT/'runs/branch_v1';op=ROOT/'runs/open_set_v1'
    for folder in [base,sensor,branch,op]:verify_manifest(folder)
    tr=load_partition(ROOT/'artifacts/data_v1/train.npz');val=load_partition(ROOT/'artifacts/data_v1/validation.npz')
    normal=val['run_id']=='T2';scaler=joblib.load(sensor/'models/scaler23.joblib')
    np.testing.assert_allclose(scaler.mean_,tr['x'][tr['run_id']=='T1',:23].mean(0),rtol=1e-12,atol=1e-12)
    xv=scaler.transform(val['x'][:,:23]);sensor_table=pd.read_csv(sensor/'validation_metrics.csv')
    with threadpool_limits(limits=4):
        count=0
        for row in sensor_table.to_dict('records'):
            name,dim,seed=row['model'],int(row['dimensions']),int(row['seed'])
            with np.load(sensor/'scores'/f'{name}_d{dim}_seed{seed}.npz') as d:saved=d['score'];threshold=float(d['threshold'])
            if dim==24:
                with np.load(base/'scores'/f'{name}_seed{seed}.npz') as d:score=d['score']
            elif name=='pca95':
                pca=joblib.load(sensor/'models/pca95_d23.joblib');score=((xv-pca.inverse_transform(pca.transform(xv)))**2).mean(1)
            elif name=='lof20':score=-joblib.load(sensor/'models/lof20_d23.joblib').score_samples(xv)
            else:
                model=XGBClassifier(n_jobs=4);model.load_model(sensor/'models'/f'{name}_d23_seed{seed}.json')
                features=causal23(val['causal']) if '_causal_' in name else val['x'][:,:23]
                score=model.predict_proba(features)[:,1]
            np.testing.assert_allclose(score,saved,rtol=1e-12,atol=1e-12)
            actual=detection_metrics(val['y'],score,threshold)
            for field in ['f1','recall','precision','fpr','roc_auc','average_precision']:
                np.testing.assert_allclose(actual[field],row[field],rtol=1e-12,atol=1e-12)
            count+=1
        write_json(sensor/'audit.json',dict(rows_checked=count,new_models_reloaded=8,reused_scores_checked=8,test_evaluated=False))
        # Independently reconstruct the two calibrated max fusions and pressure-only control.
        scal=joblib.load(base/'models/normal_scaler.joblib')
        pressure=np.abs((val['x'][:,23]-scal.mean_[23])/scal.scale_[23]);pq=normal_threshold(pressure[normal])
        table=pd.read_csv(branch/'validation_metrics.csv');scores={'pressure_only':pressure}
        for name in ['pca95','lof20']:
            with np.load(sensor/'scores'/f'{name}_d23_seed-1.npz') as d:process=d['score']
            scores[name+'_process_pressure']=np.maximum(process/normal_threshold(process[normal]),pressure/pq)
        for name,score in scores.items():
            threshold=normal_threshold(score[normal]);actual=detection_metrics(val['y'],score,threshold)
            with np.load(branch/'scores'/f'{name}.npz') as d:np.testing.assert_array_equal(score,d['score'])
            row=table[table.model==name].iloc[0]
            for field in ['f1','recall','fpr','threshold']:np.testing.assert_allclose(actual[field],row[field],rtol=1e-12,atol=1e-12)
        write_json(branch/'audit.json',dict(fusion_scores_reconstructed=3,normal_only_calibration_verified=True,test_evaluated=False))
        # Open-set: explicit training mask, no unknown class in centroid fitting/calibration.
        used=tr['fault']!=6;ta=used&(tr['y']==1)
        known=(val['y']==1)&np.isin(val['fault'],range(1,6));unknown=(val['y']==1)&(val['fault']==6)
        truth=np.where(unknown,99,val['fault_target']);normal_all=val['y']==0
        distance_model=joblib.load(op/'models/known_distance.joblib');xt=scal.transform(tr['x']);xv=scal.transform(val['x'])
        means=np.stack([xt[ta&(tr['fault']==f)].mean(0) for f in range(1,6)])
        np.testing.assert_allclose(means,distance_model['means'],rtol=1e-12,atol=1e-12)
        distance=minimum_distance(xv,means,distance_model['precision'])
        np.testing.assert_allclose(normal_threshold(distance[known],.95),distance_model['threshold'],rtol=1e-12,atol=1e-12)
        with np.load(base/'scores/pca95_seed-1.npz') as d:gate=d['score']>float(d['threshold'])
        table=pd.read_csv(op/'open_set_validation.csv');cal=json.loads((op/'calibration.json').read_text())
        for c in cal:
            seed=c['seed'];binary=XGBClassifier(n_jobs=4);binary.load_model(op/'models'/f'known_binary_seed{seed}.json')
            model=XGBClassifier(n_jobs=4);model.load_model(op/'models'/f'known5_seed{seed}.json')
            probability=model.predict_proba(val['x']);novelty=1-probability.max(1)
            assert probability.shape[1]==5
            with np.load(op/'scores'/f'seed{seed}.npz') as saved:
                np.testing.assert_array_equal(probability,saved['probability'])
                np.testing.assert_array_equal(binary.predict_proba(val['x'])[:,1],saved['binary_score'])
                np.testing.assert_allclose(distance,saved['distance'],rtol=1e-12,atol=1e-12)
                for name,score in [('msp',novelty),('distance',distance)]:
                    threshold=normal_threshold(score[known],.95)
                    np.testing.assert_allclose(threshold,c[name+'_threshold'],rtol=1e-12,atol=1e-12)
                    rejected=gate&(score>threshold);output=np.where(gate,np.where(rejected,99,probability.argmax(1)+1),0)
                    np.testing.assert_array_equal(output,saved[name+'_output'])
                    row=table[(table.seed==seed)&(table.method==name)].iloc[0]
                    values=dict(unknown_rejection_recall=rejected[unknown].mean(),known_false_unknown_rate=rejected[known].mean(),
                        normal_alarm_rate=gate[normal_all].mean(),unknown_precision=unknown[rejected].mean(),
                        end_to_end_macro_f1=f1_score(truth,output,labels=[0,1,2,3,4,5,99],average='macro',zero_division=0))
                    for field,v in values.items():np.testing.assert_allclose(v,row[field],rtol=1e-12,atol=1e-12)
        write_json(op/'audit.json',dict(supervised_models_reloaded=6,centroids_checked=True,
            known_only_calibration_reconstructed=True,rejection_outputs_and_metrics_verified=True,
            unknown_not_in_training_mask=True,test_evaluated=False))
    print('Sensor ablation, branch fusion and open-set outputs verified; no final test prediction.')


if __name__=='__main__':audit()

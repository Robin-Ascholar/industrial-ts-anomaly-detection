import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ROOT,sha256,write_json


def plot():
    out=ROOT/'runs/research_figures_v2'
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    source=[]
    sensor_path=ROOT/'runs/sensor_v1/validation_metrics.csv';sf_path=ROOT/'runs/sensor_v1/per_fault.csv'
    branch_path=ROOT/'runs/branch_v1/validation_metrics.csv';bf_path=ROOT/'runs/branch_v1/per_fault.csv'
    s=pd.read_csv(sensor_path);sf=pd.read_csv(sf_path);b=pd.read_csv(branch_path);bf=pd.read_csv(bf_path)
    source += [sensor_path,sf_path,branch_path,bf_path]
    labels=['LOF-24','LOF-23','LOF split-branch','PCA-24','PCA split-branch']
    f1=[float(s[(s.model=='lof20')&(s.dimensions==d)].f1.iloc[0]) for d in (24,23)]
    f1 += [float(b[b.model=='lof20_process_pressure'].f1.iloc[0]),float(s[(s.model=='pca95')&(s.dimensions==24)].f1.iloc[0]),float(b[b.model=='pca95_process_pressure'].f1.iloc[0])]
    recall=[float(sf[(sf.model=='lof20')&(sf.dimensions==d)&(sf.fault==6)].recall.iloc[0]) for d in (24,23)]
    recall += [float(bf[(bf.model=='lof20_process_pressure')&(bf.fault==6)].recall.iloc[0]),float(sf[(sf.model=='pca95')&(sf.dimensions==24)&(sf.fault==6)].recall.iloc[0]),float(bf[(bf.model=='pca95_process_pressure')&(bf.fault==6)].recall.iloc[0])]
    fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    for ax,values,title in zip(axes,[f1,recall],['Overall validation F1','Fault6 validation recall']):
        ax.bar(labels,values,color=['#8491a3','#5ea4c0','#279865','#8491a3','#279865'])
        ax.set_ylim(0,1.1);ax.set_title(title);ax.tick_params(axis='x',labelrotation=25)
        for i,v in enumerate(values):ax.text(i,v+.015,f'{v:.3f}',ha='center',fontsize=9)
    fig.suptitle('Sensor ablation and branch fusion (VALIDATION only)');fig.tight_layout()
    fig.savefig(out/'06_sensor_branch.png',dpi=180);plt.close(fig)
    temporal_path=ROOT/'runs/temporal_v1/analysis/validation_metrics.csv';residual_path=ROOT/'runs/residual_v1/analysis/validation_metrics.csv'
    t=pd.read_csv(temporal_path);r=pd.read_csv(residual_path);source += [temporal_path,residual_path]
    abs24=t[(t.kind=='transformer')&(t.length==60)&(t.dimensions==24)]
    res24=r[(r.kind=='transformer_residual')&(r.dimensions==24)]
    abs23=t[(t.kind=='transformer')&(t.dimensions==23)];res23=r[(r.kind=='transformer_residual')&(r.dimensions==23)]
    groups=[abs24,res24,abs23,res23];names=['Absolute24','Residual24','Absolute23','Residual23']
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    for ax,field,title in [(axes[0],'normal_T2_full_mse','Normal forecast MSE (lower is better)'),(axes[1],'f1','Anomaly detection F1 (higher is better)')]:
        mu=[g[field].mean() for g in groups];sd=[g[field].std(ddof=1) for g in groups]
        ax.bar(names,mu,yerr=sd,capsize=3,color=['#8491a3','#d98553','#8491a3','#d98553']);ax.set_title(title);ax.tick_params(axis='x',labelrotation=20)
        if field=='normal_T2_full_mse':ax.set_yscale('log')
        else:ax.set_ylim(0,1.05)
    fig.suptitle('VALIDATION: accurate forecasting need not detect persistent faults (mean +/- SD)')
    fig.tight_layout();fig.savefig(out/'07_prediction_vs_detection.png',dpi=180);plt.close(fig)
    open_path=ROOT/'runs/open_set_v1/open_set_validation.csv';op=pd.read_csv(open_path);source.append(open_path)
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(2)
    for j,(field,label) in enumerate([('unknown_rejection_recall','Unknown rejection recall'),('unknown_precision','Unknown precision'),('known_false_unknown_rate','Known mistaken as unknown')]):
        g=op.groupby('method')[field].agg(['mean','std']).reindex(['msp','distance'])
        ax.bar(x+(j-1)*.25,g['mean'],width=.25,yerr=g['std'],capsize=3,label=label)
    ax.set_xticks(x,['Softmax-confidence rejection','Known-class distance rejection'])
    ax.set(ylim=(0,1.1),ylabel='Fraction')
    fig.suptitle('VALIDATION: Fault6 held out of fitting/calibration, not a whole-study blind test',fontsize=11,y=.99)
    fig.legend(loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,fontsize=8)
    fig.text(.5,.855,'Error bars: sample SD across classifier seeds, not a CI; distance rejector is shared across seeds.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,0,1,.84]);fig.savefig(out/'08_open_set_tradeoff.png',dpi=180);plt.close(fig)
    # Physical scale check from normal training/calibration, not inferred fault labels.
    a=np.load(ROOT/'artifacts/data_v1/train.npz');v=np.load(ROOT/'artifacts/data_v1/validation.npz')
    x1=a['x'][a['run_id']=='T1',23];x2=v['x'][v['run_id']=='T2',23]
    fig,ax=plt.subplots(figsize=(7,4));ax.boxplot([x1,x2],labels=['T1 normal training','T2 normal calibration'],showfliers=False)
    ax.set(title='PT417 normal-run shift (raw sensor units)',ylabel='2-inch line pressure (MPa)')
    fig.tight_layout();fig.savefig(out/'09_normal_sensor_shift.png',dpi=180);plt.close(fig);a.close();v.close()
    write_json(out/'manifest.json',dict(scope='validation/raw normal runs only',
        source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in source},
        image_sha256={p.name:sha256(p) for p in out.glob('*.png')}))


if __name__=='__main__':plot()

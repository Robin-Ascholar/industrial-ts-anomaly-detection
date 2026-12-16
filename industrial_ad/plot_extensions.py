import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ROOT, sha256, write_json


def plot(run,out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    budget=pd.read_csv(run/'label_budget_validation.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for name,group in budget.groupby('weighting'):
        stats=group.groupby('fraction')[['f1','recall']].agg(['mean','std'])
        x=stats.index.to_numpy()
        for ax,field in zip(axes,['f1','recall']):
            mu=stats[field]['mean'].to_numpy();sd=stats[field]['std'].to_numpy()
            ax.plot(x,mu,marker='o',label=name)
            ax.fill_between(x,np.maximum(0,mu-sd),np.minimum(1,mu+sd),alpha=.16)
            ax.set_xscale('log');ax.set_xticks([.03,.1,.3,1],['3%','10%','30%','100%'])
            ax.set(ylim=(0,1.02),xlabel='Retained anomaly training labels',ylabel=field)
    axes[0].legend();fig.suptitle('VALIDATION only: label scarcity (mean +/- sample SD; 3 joint seeds, not a CI)')
    fig.tight_layout();fig.savefig(out/'04_label_budget.png',dpi=180);plt.close(fig)
    cls=pd.read_csv(run/'fault_diagnosis_validation.csv')
    fig,ax=plt.subplots(figsize=(8,4.6))
    for j,(scope,label) in enumerate([('true_anomalies_conditional','Given true anomaly (6 classes)'),('end_to_end_7class','Detection + diagnosis (7 classes)')]):
        g=cls[cls.scope==scope].groupby('feature').macro_f1.agg(['mean','std']).reindex(['raw','causal'])
        ax.bar(np.arange(2)+(j-.5)*.34,g['mean'],width=.34,yerr=g['std'],capsize=4,label=label)
    ax.set_xticks([0,1],['Raw features','Causal features'])
    ax.set(ylim=(0,1.05),ylabel='Macro-F1',title='VALIDATION only: conditional diagnosis is not end-to-end success')
    ax.legend(loc='lower right');fig.tight_layout();fig.savefig(out/'05_diagnosis_pipeline.png',dpi=180);plt.close(fig)
    write_json(out/'manifest.json',{'scope':'validation only',
        'inputs':{p.name:sha256(p) for p in [run/'label_budget_validation.csv',run/'fault_diagnosis_validation.csv']},
        'images':{p.name:sha256(p) for p in out.glob('*.png')}})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=ROOT/'runs/extensions_v1')
    p.add_argument('--out',type=Path,default=ROOT/'runs/extensions_v1/figures')
    a=p.parse_args();plot(a.run,a.out)

"""只读开发集结果；验证图绝不冒充最终测试图。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ROOT, sha256, write_json


def main(data, run, out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    runs=pd.read_csv(data/'runs.csv')
    means=pd.read_csv(run/'validation_mean.csv',index_col=0)
    # Label auditing, not inferred model labels.
    faulty=runs[runs.fault>0]
    fig,ax=plt.subplots(figsize=(11,4.5))
    a=np.arange(len(faulty))
    ax.bar(a-.19,faulty.paper_anomaly,width=.38,label='Published intervals')
    ax.bar(a+.19,faulty.evo_anomaly,width=.38,label='EvoFault departure')
    ax.set_xticks(a,faulty.run_id,rotation=45,ha='right')
    ax.set(ylabel='Anomalous seconds',title='Annotation audit: two sources are not identical')
    ax.legend();fig.tight_layout();fig.savefig(out/'01_label_audit.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    means[['precision','recall','f1']].plot.bar(ax=axes[0],ylim=(0,1),rot=60)
    axes[0].set(title='VALIDATION only: detection quality',ylabel='Score')
    means[['fpr']].plot.bar(ax=axes[1],ylim=(0,1),rot=60,legend=False,color='tab:red')
    axes[1].set(title='VALIDATION only: false positive rate',ylabel='Fraction of normal samples')
    fig.tight_layout();fig.savefig(out/'02_validation_comparison.png',dpi=180);plt.close(fig)
    d=pd.read_csv(run/'train_counts.csv')
    counts=d[d.fault_target>0].groupby('fault_target')['count'].sum().reindex(range(1,7),fill_value=0)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar([f'Fault{i}' for i in counts.index],counts)
    ax.set(ylabel='Labeled training seconds',title='Fault-class imbalance after split and warmup')
    for i,n in enumerate(counts):ax.text(i,n,str(n),ha='center',va='bottom')
    ax.margins(y=.17);fig.tight_layout();fig.savefig(out/'03_training_fault_counts.png',dpi=180);plt.close(fig)
    write_json(out/'manifest.json',{'scope':'validation and data audit only; not test results',
        'inputs':{str(p.relative_to(ROOT)):sha256(p) for p in [data/'runs.csv',run/'validation_mean.csv',run/'train_counts.csv']},
        'images':{p.name:sha256(p) for p in out.glob('*.png')}})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--run',type=Path,default=ROOT/'runs/baseline_v2')
    p.add_argument('--out',type=Path,default=ROOT/'runs/baseline_v2/figures')
    a=p.parse_args();main(a.data,a.run,a.out)

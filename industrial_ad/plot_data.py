import argparse
import zipfile
import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

from .common import ROOT,load_protocol,sha256,write_json
from .data import FEATURE_NAMES,interval_labels


def plot(out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    p=load_protocol();archive=ROOT/p['dataset']
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    with zipfile.ZipFile(archive) as z:
        prefix='MultiphaseFlowFacilitydataset/CVACaseStudy/'
        normal=loadmat(io.BytesIO(z.read(prefix+'Training.mat')))['T1']
        series={'T1':normal}
        for fault in range(1,7):
            key=f'Set{fault}_1';series[key]=loadmat(io.BytesIO(z.read(prefix+f'FaultyCase{fault}.mat')))[key]
    for key,x in series.items():
        intervals=p['fault_intervals_1based_inclusive'].get(key,[])
        fig,axes=plt.subplots(4,1,figsize=(10,7),sharex=True)
        for ax,j,label in zip(axes,[0,7,8,23],['Air pressure (MPa)','Air flow (Sm3/s)','Water flow (kg/s)','2-inch pressure (MPa)']):
            ax.plot(np.arange(1,len(x)+1),x[:,j],lw=.6)
            for a,b in intervals:ax.axvspan(a,b,color='tab:red',alpha=.15)
            ax.set_ylabel(label,fontsize=9)
        axes[0].set_title(f'{key}: raw development-run signals (red = published fault intervals)')
        axes[-1].set_xlabel('Seconds in original run (1-based)')
        fig.tight_layout();fig.savefig(out/f'raw_{key}.png',dpi=160);plt.close(fig)
    corr=np.corrcoef(normal[120:].T)
    pd.DataFrame(corr,index=FEATURE_NAMES,columns=FEATURE_NAMES).to_csv(out/'T1_correlation.csv')
    fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1)
    ax.set_xticks(range(24),range(1,25));ax.set_yticks(range(24),range(1,25))
    ax.set(title='Normal training T1: variable correlation',xlabel='Variable number (see variable table)',ylabel='Variable number')
    fig.colorbar(im,ax=ax,label='Pearson r');fig.tight_layout();fig.savefig(out/'T1_correlation.png',dpi=160);plt.close(fig)
    pd.DataFrame(dict(number=range(1,25),feature=FEATURE_NAMES)).to_csv(out/'variable_table.csv',index=False)
    write_json(out/'manifest.json',dict(scope='raw development runs and normal T1 only; no final test plots',
        archive_sha256=sha256(archive),images={p.name:sha256(p) for p in out.glob('*.png')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'runs/data_figures_v1')
    plot(p.parse_args().out)

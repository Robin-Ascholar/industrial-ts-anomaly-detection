import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .common import ROOT,sha256,write_json
from .temporal_data import raw_partition,make_windows
from .temporal_models import Forecaster
from .residual_model import ResidualForecaster
from .train_temporal import predict


def audit(data,run):
    target=run/'gpu_audit.json'
    if target.exists():raise FileExistsError(target)
    done=json.loads((run/'completion.json').read_text())
    for name,h in done['output_sha256'].items():assert sha256(run/name)==h,name
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    val=raw_partition(data/'validation.npz')
    with np.load(run/'normalizer.npz') as d:mean,scale,vi=d['mean'],d['scale'],d['validation_indices']
    x=((val['x']-mean)/scale).astype(np.float32)
    checked=[]
    with threadpool_limits(limits=4):
        for info in json.loads((run/'training_records.json').read_text()):
            name,dim=info['name'],info['dimensions']
            with np.load(run/'scores'/f'{name}.npz') as d:saved=d['prediction']
            if info['kind']=='persistence':pred=x[vi-1,:dim]
            elif info['kind']=='ridge':
                windows=make_windows(x,val,vi,60,dim).reshape(len(vi),-1).astype(np.float64)
                with np.load(run/'models'/f'ridge_d{dim}.npz') as d:pred=(windows-d['xmean'])@d['weight']+d['ymean']
            else:
                checkpoint=torch.load(run/'models'/f'{name}.pt',map_location='cpu',weights_only=True)
                cfg=checkpoint['config'];cls=ResidualForecaster if cfg.get('residual_prediction',False) else Forecaster
                model=cls(checkpoint['kind'],checkpoint['length'],dim,cfg).to('cuda')
                model.load_state_dict(checkpoint['state_dict'])
                windows=make_windows(x,val,vi,checkpoint['length'],dim)
                pred=predict(model,windows,cfg['prediction_batch_size'],torch.device('cuda'))
                del model;torch.cuda.empty_cache()
            np.testing.assert_allclose(pred,saved,rtol=1e-6,atol=1e-6)
            checked.append(dict(name=name,max_absolute_error=float(np.max(np.abs(pred-saved)))))
            print('Reload verified',name,checked[-1]['max_absolute_error'],flush=True)
    write_json(target,dict(models_or_controls_checked=len(checked),checks=checked,test_evaluated=False,
        completion_manifest_verified=True,tolerance='rtol=1e-6, atol=1e-6'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--run',type=Path,default=ROOT/'runs/temporal_v1');a=p.parse_args();audit(a.data,a.run)

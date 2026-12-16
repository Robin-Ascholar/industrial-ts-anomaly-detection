import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from threadpoolctl import threadpool_limits

from .common import ROOT,sha256,write_json
from .residual_model import ResidualForecaster
from .temporal_data import eligible_indices,make_windows,raw_partition
from .train_temporal import seed_all,predict


def run(data,reference,out):
    if out.exists():raise FileExistsError(out)
    base_path=ROOT/'configs/temporal_v1.json';extra_path=ROOT/'configs/residual_v1.json'
    extra=json.loads(extra_path.read_text());config={**json.loads(base_path.read_text()),**extra}
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda');torch.set_num_threads(config['cpu_threads'])
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    done=json.loads((reference/'completion.json').read_text())
    for name,h in done['output_sha256'].items():assert sha256(reference/name)==h,name
    out.mkdir(parents=True);(out/'models').mkdir();(out/'scores').mkdir()
    sources=[base_path,extra_path,Path(__file__),ROOT/'industrial_ad/residual_model.py',reference/'completion.json']
    write_json(out/'pre_run_lock.json',dict(config=config,source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        scope='validation only; residual variant planned after normal-T2 diagnosis, no test use'))
    raw=raw_partition(data/'train.npz');val=raw_partition(data/'validation.npz')
    with np.load(reference/'normalizer.npz') as d:
        arrays={k:d[k] for k in d.files};mean,scale=d['mean'],d['scale'];ids=d['forecast_training_indices'];vi=d['validation_indices']
    np.savez_compressed(out/'normalizer.npz',**arrays)
    with np.load(reference/'validation_metadata.npz') as d:np.savez_compressed(out/'validation_metadata.npz',**{k:d[k] for k in d.files})
    tx=((raw['x']-mean)/scale).astype(np.float32);vx=((val['x']-mean)/scale).astype(np.float32)
    stop=np.flatnonzero(val['run_id'][vi]=='T2')[::config['training_stride']]
    normal=val['run_id'][vi]=='T2';records=[]
    with threadpool_limits(limits=config['cpu_threads']):
        for kind,dimensions in config['jobs']:
            length=config['window'];xt=make_windows(tx,raw,ids,length,dimensions);xv=make_windows(vx,val,vi,length,dimensions)
            xs,ys=xv[stop].copy(),vx[vi[stop],:dimensions].copy();yt=tx[ids,:dimensions].copy()
            for seed in config['seeds']:
                seed_all(seed);model=ResidualForecaster(kind,length,dimensions,config).to(device)
                opt=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
                loader=DataLoader(TensorDataset(torch.from_numpy(xt),torch.from_numpy(yt)),batch_size=config['batch_size'],
                    shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
                best=float('inf');state=None;history=[];bad=0;best_epoch=0
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                for epoch in range(1,config['epochs']+1):
                    model.train();total=0.;count=0
                    for xb,yb in loader:
                        xb,yb=xb.to(device),yb.to(device);opt.zero_grad(set_to_none=True)
                        loss=nn.functional.mse_loss(model(xb),yb)
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip']);opt.step()
                        total+=float(loss.detach())*len(xb);count+=len(xb)
                    err=predict(model,xs,config['prediction_batch_size'],device)-ys;mse=float(np.mean(err.astype(np.float64)**2))
                    history.append(dict(epoch=epoch,train_mse=total/count,normal_T2_mse=mse))
                    if mse<best-config['min_delta']:
                        best=mse;best_epoch=epoch;bad=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    else:bad+=1
                    if epoch==1 or epoch%5==0:print(f'residual {kind} D{dimensions} seed{seed} epoch{epoch} normal MSE={mse:.6g}',flush=True)
                    if bad>=config['patience']:break
                model.load_state_dict(state);torch.cuda.synchronize();fit=time.perf_counter()-start
                name=f'{kind}_residual_w60_d{dimensions}_seed{seed}'
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},kind=kind,
                    length=length,dimensions=dimensions,config=config),out/'models'/f'{name}.pt')
                start=time.perf_counter();pred=predict(model,xv,config['prediction_batch_size'],device);torch.cuda.synchronize();elapsed=time.perf_counter()-start
                error=(pred.astype(np.float64)-vx[vi,:dimensions].astype(np.float64))**2
                np.savez_compressed(out/'scores'/f'{name}.npz',prediction=pred,squared_error=error,score=error.mean(1))
                records.append(dict(name=name,kind=kind+'_residual',length=length,dimensions=dimensions,seed=seed,
                    normal_T2_full_mse=float(error[normal].mean()),fit_seconds=fit,score_seconds=elapsed,history=history,
                    best_epoch=best_epoch,epochs_run=len(history),parameters=sum(p.numel() for p in model.parameters()),
                    peak_torch_allocated_bytes=int(torch.cuda.max_memory_allocated()),peak_torch_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                    validation_rows=len(vi)))
                write_json(out/'training_records.json',records)
                print(name,'saved normal-MSE',records[-1]['normal_T2_full_mse'],flush=True)
                del model;torch.cuda.empty_cache()
    write_json(out/'environment.json',dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
        cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),deterministic_algorithms=True))
    write_json(out/'completion.json',dict(neural_fits=9,test_evaluated=False,
        output_sha256={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--reference',type=Path,default=ROOT/'runs/temporal_v1');p.add_argument('--out',type=Path,default=ROOT/'runs/residual_v1')
    a=p.parse_args();run(a.data,a.reference,a.out)

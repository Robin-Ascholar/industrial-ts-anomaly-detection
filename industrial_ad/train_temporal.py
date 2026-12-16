"""在独立GPU环境训练；只读 train/validation，分析由原CPU环境完成。"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')

import argparse
import copy
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from .common import ROOT,sha256,write_json
from .temporal_data import eligible_indices,make_windows,raw_partition,standardizer
from .temporal_models import Forecaster


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def predict(model,x,batch,device):
    model.eval();parts=[]
    with torch.no_grad():
        for a in range(0,len(x),batch):parts.append(model(torch.from_numpy(x[a:a+batch]).to(device)).cpu().numpy())
    return np.concatenate(parts)


def train_one(kind,length,dimensions,seed,config,xtrain,ytrain,xstop,ystop,device):
    seed_all(seed)
    model=Forecaster(kind,length,dimensions,config).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(torch.from_numpy(xtrain),torch.from_numpy(ytrain)),
        batch_size=config['batch_size'],shuffle=True,num_workers=0,generator=generator)
    best=float('inf');state=None;bad=0;best_epoch=0;history=[]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        model.train();total=0.;count=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device)
            optim.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(model(xb),yb)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip']);optim.step()
            total+=float(loss.detach())*len(xb);count+=len(xb)
        residual=predict(model,xstop,config['prediction_batch_size'],device)-ystop
        mse=float(np.mean(residual.astype(np.float64)**2))
        history.append(dict(epoch=epoch,train_mse=total/count,normal_T2_mse=mse))
        if mse < best-config['min_delta']:
            best=mse;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0;best_epoch=epoch
        else:bad+=1
        if epoch==1 or epoch%5==0:print(f'{kind} L={length} D={dimensions} seed={seed} epoch={epoch} T2-MSE={mse:.6g}',flush=True)
        if bad>=config['patience']:break
    model.load_state_dict(state);model.eval();torch.cuda.synchronize()
    return model,dict(seed=seed,kind=kind,length=length,dimensions=dimensions,best_epoch=best_epoch,
        epochs_run=len(history),best_stopping_mse=best,history=history,
        fit_seconds=time.perf_counter()-started,parameters=sum(p.numel() for p in model.parameters()),
        peak_torch_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        peak_torch_reserved_bytes=int(torch.cuda.max_memory_reserved()))


def run(data,out,config_path):
    if out.exists():raise FileExistsError(out)
    config=json.loads(config_path.read_text())
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; do not silently change hardware')
    device=torch.device('cuda')
    torch.set_num_threads(config['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.mha.set_fastpath_enabled(False)
    source=[config_path,data/'manifest.json',ROOT/'industrial_ad/temporal_data.py',
        ROOT/'industrial_ad/temporal_models.py',Path(__file__)]
    manifest=json.loads((data/'manifest.json').read_text())
    for name,h in manifest['artifact_sha256'].items():
        if sha256(data/name)!=h:raise ValueError(f'Data changed: {name}')
    out.mkdir(parents=True);(out/'models').mkdir();(out/'scores').mkdir()
    write_json(out/'pre_run_lock.json',dict(config=config,source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in source},
        scope='validation only; no final test prediction'))
    raw=raw_partition(data/'train.npz');val=raw_partition(data/'validation.npz')
    mean,scale,normal_ids=standardizer(raw,config['warmup'])
    ids=eligible_indices(raw,config['warmup'],only_run='T1',stride=config['training_stride'])
    vi=eligible_indices(val,config['warmup'])
    stop_mask=val['run_id'][vi]=='T2';stop_ids=np.flatnonzero(stop_mask)[::config['training_stride']]
    trainx=((raw['x']-mean)/scale).astype(np.float32);valx=((val['x']-mean)/scale).astype(np.float32)
    np.savez_compressed(out/'normalizer.npz',mean=mean,scale=scale,normalizer_training_indices=normal_ids,
        forecast_training_indices=ids,validation_indices=vi)
    np.savez_compressed(out/'validation_metadata.npz',**{k:val[k][vi] for k in ['y','y_evo','fault','run_id','segment_id','second']})
    records=[]

    def save(name,pred,dimensions,info):
        error=(pred.astype(np.float64)-valx[vi,:dimensions].astype(np.float64))**2
        np.savez_compressed(out/'scores'/f'{name}.npz',prediction=pred,squared_error=error,score=error.mean(1))
        record=dict(name=name,**info,normal_T2_full_mse=float(error[stop_mask].mean()),validation_rows=len(vi))
        records.append(record);write_json(out/'training_records.json',records)
        print(name,'saved; T2 full MSE',record['normal_T2_full_mse'],flush=True)

    with threadpool_limits(limits=config['cpu_threads']):
        for dimensions in (24,23):
            save(f'persistence_d{dimensions}',valx[vi-1,:dimensions],dimensions,
                dict(kind='persistence',length=1,dimensions=dimensions,seed=-1,fit_seconds=0.,parameters=0))
        for dimensions in (24,23):
            length=60;tr=make_windows(trainx,raw,ids,length,dimensions).reshape(len(ids),-1).astype(np.float64)
            v=make_windows(valx,val,vi,length,dimensions).reshape(len(vi),-1).astype(np.float64)
            target=trainx[ids,:dimensions].astype(np.float64);mx,my=tr.mean(0),target.mean(0)
            a=tr-mx;b=target-my;start=time.perf_counter()
            weight=np.linalg.solve(a.T@a+config['ridge_alpha']*np.eye(a.shape[1]),a.T@b)
            fit=time.perf_counter()-start
            np.savez_compressed(out/'models'/f'ridge_d{dimensions}.npz',weight=weight,xmean=mx,ymean=my)
            start=time.perf_counter();pred=(v-mx)@weight+my;seconds=time.perf_counter()-start
            save(f'ridge_d{dimensions}',pred,dimensions,dict(kind='ridge',length=60,dimensions=dimensions,seed=-1,
                fit_seconds=fit,score_seconds=seconds,parameters=int(weight.size+my.size)))
            del tr,v,a,b
        jobs=[('mlp',60,24)]+[('transformer',w,24) for w in config['transformer_windows']]+[('transformer',60,23)]
        for kind,length,dimensions in jobs:
            xt=make_windows(trainx,raw,ids,length,dimensions)
            xv=make_windows(valx,val,vi,length,dimensions)
            xs=xv[stop_ids].copy();ys=valx[vi[stop_ids],:dimensions].copy()
            for seed in config['seeds']:
                model,info=train_one(kind,length,dimensions,seed,config,xt,trainx[ids,:dimensions].copy(),xs,ys,device)
                name=f'{kind}_w{length}_d{dimensions}_seed{seed}'
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    kind=kind,length=length,dimensions=dimensions,config=config),out/'models'/f'{name}.pt')
                torch.cuda.synchronize();start=time.perf_counter()
                prediction=predict(model,xv,config['prediction_batch_size'],device);torch.cuda.synchronize()
                info['score_seconds']=time.perf_counter()-start
                save(name,prediction,dimensions,info)
                del model;torch.cuda.empty_cache()
            del xt,xv,xs,ys
        pools=threadpool_info()
    write_json(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
        cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),threadpools=pools,
        deterministic_algorithms=True,tf32=False,flash_sdp=False,math_sdp=True,
        timing='GPU fit includes normal T2 stopping evaluation; prediction includes device transfers and sync; no raw I/O. Allocator peak is not total process/GPU memory.'))
    write_json(out/'completion.json',dict(date='2026-12-10',scope='validation_only',test_evaluated=False,
        neural_fits=15,ridge_fits=2,persistence_controls=2,scores_saved=len(records),
        output_sha256={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'artifacts/data_v1')
    p.add_argument('--out',type=Path,default=ROOT/'runs/temporal_v1')
    p.add_argument('--config',type=Path,default=ROOT/'configs/temporal_v1.json')
    a=p.parse_args();run(a.data,a.out,a.config)

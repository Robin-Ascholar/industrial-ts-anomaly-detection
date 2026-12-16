import math

import torch
from torch import nn


class Forecaster(nn.Module):
    def __init__(self,kind,length,dimensions,config):
        super().__init__()
        self.kind,self.length,self.dimensions=kind,length,dimensions
        if kind=='mlp':
            self.net=nn.Sequential(nn.Flatten(),nn.Linear(length*dimensions,config['mlp_hidden']),
                nn.ReLU(),nn.Dropout(config['dropout']),nn.Linear(config['mlp_hidden'],dimensions))
        elif kind=='transformer':
            width=config['d_model']
            self.embedding=nn.Linear(dimensions,width)
            position=torch.arange(120).unsqueeze(1)
            freq=torch.exp(torch.arange(0,width,2)*(-math.log(10000.)/width))
            enc=torch.zeros(120,width);enc[:,0::2]=torch.sin(position*freq);enc[:,1::2]=torch.cos(position*freq)
            self.register_buffer('position',enc.unsqueeze(0))
            layer=nn.TransformerEncoderLayer(d_model=width,nhead=config['heads'],
                dim_feedforward=config['ffn'],dropout=config['dropout'],batch_first=True)
            self.encoder=nn.TransformerEncoder(layer,num_layers=config['layers'],enable_nested_tensor=False)
            self.output=nn.Linear(width,dimensions)
            # Encoder clones must not share identical initial weight values.
            for p in self.parameters():
                if p.ndim>1:nn.init.xavier_uniform_(p)
        else:raise ValueError(kind)

    def forward(self,past):
        if past.shape[1:]!=(self.length,self.dimensions):raise ValueError('Incorrect input window')
        if self.kind=='mlp':return self.net(past)
        # All supplied tokens are historical; bidirectional attention within the
        # past-only window does not expose the future forecast target.
        h=self.embedding(past)+self.position[:,:self.length]
        return self.output(self.encoder(h)[:,-1])

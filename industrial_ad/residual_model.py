from torch import nn

from .temporal_models import Forecaster


class ResidualForecaster(nn.Module):
    def __init__(self,kind,length,dimensions,config):
        super().__init__()
        self.backbone=Forecaster(kind,length,dimensions,config)

    def forward(self,past):
        return past[:,-1]+self.backbone(past)

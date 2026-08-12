import torch.nn as nn
from typing import Callable, Dict
from model.wtnet import FRBWaveletNet

MODEL_REGISTRY: Dict[str, Callable] = {}

def register_model(name: str):

    def decorator(func: Callable):
        MODEL_REGISTRY[name] = func
        return func

    return decorator

def create_model(model_name: str, **kwargs) -> nn.Module:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_name](**kwargs)

@register_model('wtnet')
def _create_wavelet(num_classes: int = 2, in_channels: int = 1, **kwargs):
    return FRBWaveletNet(num_classes=num_classes, in_channels=in_channels)




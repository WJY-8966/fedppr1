import torch
import torch.nn as nn
from typing import Dict, List


# ==============================
# 8) FedAvg utilities
# ==============================
def get_state_dict_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_state_dict(model: nn.Module, state: Dict[str, torch.Tensor]):
    model.load_state_dict(state, strict=True)


def fedavg(states: List[Dict[str, torch.Tensor]], weights: List[int]) -> Dict[str, torch.Tensor]:
    total = float(sum(weights))
    out = {}
    for k in states[0].keys():
        acc = None
        for s, w in zip(states, weights):
            v = s[k].float()
            if acc is None:
                acc = v * (w / total)
            else:
                acc += v * (w / total)
        out[k] = acc
    return out











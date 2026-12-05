from __future__ import absolute_import, division, print_function
import math
import os
import typing as ty
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import Tensor

def reglu(x: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return a * F.relu(b)

def geglu(x: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return a * F.gelu(b)

def tanglu(x: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return a * torch.tanh(b)

def get_activation_fn(name: str) -> ty.Callable[[Tensor], Tensor]:
    return reglu if name == 'reglu' else geglu if name == 'geglu' else torch.sigmoid if name == 'sigmoid' else tanglu if name == 'tanglu' else getattr(F, name)
version_higher = torch.__version__ >= '1.5.0'

"""The paper's fixed configuration grid and recorded dataset inventory."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
MODELS=('autoint','excelformer','ftt','t2gformer','saint')
SIMPLE=('softmax','entmax_1_2_triton','entmax_1_5_triton','entmax_2_0')
SAINT=('softmax',)+tuple(f'{s}_{a}' for s in ('column','row','both') for a in ('1_2_triton','1_5_triton','2_0'))

def datasets(benchmark=None):
    data=json.loads((ROOT/'configs/datasets.json').read_text())
    return [d for d in data if benchmark is None or d['benchmark']==benchmark]

def variants(model):
    if model not in MODELS:raise ValueError(model)
    return SAINT if model=='saint' else SIMPLE

def plan(benchmark=None,models=None,names=None):
    return [dict(benchmark=d['benchmark'],dataset=d['dataset'],task=d['task'],model=m,variant=v)
            for d in datasets(benchmark) if names is None or d['dataset'] in names
            for m in (models or MODELS) for v in variants(m)]

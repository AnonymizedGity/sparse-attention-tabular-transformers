"""Configuration helpers for TALENT sparse-attention experiment variants."""

from __future__ import annotations

import copy
import json
from importlib import resources


SUPPORTED_MODELS = {'excelformer', 't2gformer', 'autoint', 'ftt', 'saint'}


def _merge(target, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def available_sparse_attention_variants(model_type):
    """Return the named sparse-attention variants available for a model."""
    return tuple(_load_variants(model_type))


def load_sparse_attention_config(model_type, variant):
    """Load a full TALENT config with one sparse-attention variant applied.

    The returned ``model/training/general`` dictionary can be passed directly
    to ``TALENT.run(..., config=config, tune=True)``. Optuna changes only keys
    from the ordinary model search space, so the selected normalizer and alpha
    settings remain fixed throughout tuning.
    """
    variants = _load_variants(model_type)
    if variant not in variants:
        raise KeyError(
            f"Unknown {model_type!r} sparse-attention variant {variant!r}; "
            f"choose one of {tuple(variants)}"
        )

    with resources.files('TALENT').joinpath(
        f'configs/default/{model_type}.json'
    ).open('r', encoding='utf-8') as stream:
        config = json.load(stream)[model_type]
    _merge(config, variants[variant])
    return config


def _load_variants(model_type):
    if model_type not in SUPPORTED_MODELS:
        raise KeyError(
            f"Sparse attention is not configured for {model_type!r}; "
            f"choose one of {tuple(sorted(SUPPORTED_MODELS))}"
        )
    with resources.files('TALENT').joinpath(
        f'configs/entmax/{model_type}.json'
    ).open('r', encoding='utf-8') as stream:
        return json.load(stream)

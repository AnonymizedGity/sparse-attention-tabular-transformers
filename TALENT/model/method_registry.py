"""Unified method registry for TALENT.

Single source of truth for every model's metadata: architecture, hardware,
required preprocessing policy, output type, HPO support, etc. Replaces the
giant if/elif chain in `utils.get_method()` and the hand-written argparse
`choices` lists.

The registry is also the basis of the public Python API in `TALENT.api`,
where downstream code can introspect properties of a method without having
to read its source.

Each entry is derived from the actual `__init__` asserts in the method
file (e.g. `assert(args.cat_policy == 'indices')`) plus inspection of the
`predict()` return shape, so this is not aspirational вЂ” it documents what
TALENT already requires today.

Schema:
    name            : str  -- canonical model_type string used by the CLI
    module          : str  -- importable module path (lazy-loaded on use)
    class_name      : str  -- class name inside that module
    architecture    : Architecture.DEEP | Architecture.CLASSICAL
    hardware        : Hardware.GPU | Hardware.CPU
    output_type     : OutputType.LOGITS | PROBABILITIES | CLASS_LABELS
    cat_policy      : tuple[str, ...] of allowed cat_policy values, or
                      None for "no constraint" (default standard)
    normalization   : str | None -- forced normalization or None
    num_policy      : str | None -- forced num_policy or None
    supports_hpo    : bool
    supports_regression / supports_classification : bool
    train_row_limit : int | None -- soft cap on training-set size (e.g.
                      foundation models with limited context). The runner
                      and HPO loops respect this when sampling.
    notes           : str
"""
from __future__ import annotations
import importlib
import importlib.resources as _pkg_resources
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

def resolve_bundled_path(relative: str) -> Optional[str]:
    """Resolve a path relative to the installed ``TALENT`` package.

    Returns the absolute filesystem path if the resource exists, or
    ``None`` otherwise. Use this for bundled checkpoints and configs so
    that the package keeps working regardless of the user's current
    working directory (the historical hardcoded ``"./TALENT/..."`` paths
    only worked when run from the repository root).

    Example::

        path = resolve_bundled_path("model/models/models_tabpfn/tabpfn-v2-classifier.ckpt")
        # -> "/site-packages/TALENT/model/models/models_tabpfn/tabpfn-v2-classifier.ckpt"
        #    or None if not bundled (auto-download fallback)
    """
    try:
        import TALENT
        p = _pkg_resources.files(TALENT).joinpath(relative)
        path_str = str(p)
        if os.path.exists(path_str):
            return path_str
    except Exception:
        pass
    return None

class Architecture(str, Enum):
    DEEP = 'deep'
    CLASSICAL = 'classical'

class Hardware(str, Enum):
    GPU = 'gpu'
    CPU = 'cpu'

class OutputType(str, Enum):
    """What `predict()` returns for classification tasks.

    Verified by reading each method's `predict()`:
      - LOGITS:        raw network output, needs softmax/sigmoid externally
      - PROBABILITIES: already in [0,1] summing to 1 (e.g. predict_proba)
      - CLASS_LABELS:  hard predictions (regression-only methods, or models
                       without probabilistic outputs)
    """
    LOGITS = 'logits'
    PROBABILITIES = 'probabilities'
    CLASS_LABELS = 'class_labels'
_ALL_CAT_POLICIES = ('ordinal', 'ohe', 'binary', 'hash', 'loo', 'target', 'catboost', 'tabr_ohe')

@dataclass(frozen=True)
class MethodSpec:
    name: str
    module: str
    class_name: str
    architecture: Architecture
    hardware: Hardware
    output_type: OutputType
    cat_policy: Optional[Tuple[str, ...]] = None
    normalization: Optional[str] = None
    num_policy: Optional[str] = None
    supports_hpo: bool = True
    supports_regression: bool = True
    supports_classification: bool = True
    train_row_limit: Optional[int] = None
    notes: str = ''

    def get_class(self):
        """Lazy-import the method class from its module."""
        mod = importlib.import_module(self.module)
        return getattr(mod, self.class_name)

    def validate_args(self, args) -> None:
        """Raise ValueError if `args` violates this spec's preprocessing
        constraints. Used by the high-level runner to fail fast with a
        readable message instead of an obscure `assert`.
        """
        problems: List[str] = []
        if self.cat_policy is not None and getattr(args, 'cat_policy', None) not in self.cat_policy:
            problems.append(f"cat_policy must be one of {self.cat_policy}, got {getattr(args, 'cat_policy', None)!r}")
        if self.normalization is not None and getattr(args, 'normalization', None) != self.normalization:
            problems.append(f"normalization must be {self.normalization!r}, got {getattr(args, 'normalization', None)!r}")
        if self.num_policy is not None and getattr(args, 'num_policy', None) != self.num_policy:
            problems.append(f"num_policy must be {self.num_policy!r}, got {getattr(args, 'num_policy', None)!r}")
        if not self.supports_hpo and getattr(args, 'tune', False):
            problems.append(f'{self.name} does not support HPO (set tune=False)')
        if problems:
            raise ValueError(f'Invalid args for method {self.name!r}:\n  - ' + '\n  - '.join(problems))

def _spec(name, module, class_name, architecture, hardware, output_type, **kw):
    return MethodSpec(name=name, module=module, class_name=class_name, architecture=architecture, hardware=hardware, output_type=output_type, **kw)
_DEEP = Architecture.DEEP
_CLASSICAL = Architecture.CLASSICAL
_GPU = Hardware.GPU
_CPU = Hardware.CPU
_LOGITS = OutputType.LOGITS
_PROBS = OutputType.PROBABILITIES
_LABELS = OutputType.CLASS_LABELS
_METHODS_DEEP = [_spec('autoint', 'TALENT.model.methods.autoint', 'AutoIntMethod', _DEEP, _GPU, _LOGITS, cat_policy=('indices',), supports_hpo=False), _spec('saint', 'TALENT.model.methods.saint', 'SaintMethod', _DEEP, _GPU, _LOGITS, cat_policy=('indices',), supports_hpo=False), _spec('ftt', 'TALENT.model.methods.ftt', 'FTTMethod', _DEEP, _GPU, _LOGITS, cat_policy=('indices',), supports_hpo=False), _spec('excelformer', 'TALENT.model.methods.excelformer', 'ExcelFormerMethod', _DEEP, _GPU, _LOGITS, cat_policy=_ALL_CAT_POLICIES, supports_hpo=False), _spec('t2gformer', 'TALENT.model.methods.t2gformer', 'T2GFormerMethod', _DEEP, _GPU, _LOGITS, cat_policy=('indices',), supports_hpo=False)]
_METHODS_CLASSICAL = []
METHOD_REGISTRY: Dict[str, MethodSpec] = {spec.name: spec for spec in _METHODS_DEEP + _METHODS_CLASSICAL}

def get_method_spec(name: str) -> MethodSpec:
    """Return the MethodSpec for `name`, or raise KeyError with a helpful list."""
    if name not in METHOD_REGISTRY:
        for canonical in METHOD_REGISTRY:
            if canonical.lower() == name.lower():
                return METHOD_REGISTRY[canonical]
        raise KeyError(f'Unknown method {name!r}. Available: {sorted(METHOD_REGISTRY.keys())}')
    return METHOD_REGISTRY[name]

def get_method_class(name: str):
    """Return the method class (lazy import). Replaces the if/elif chain."""
    return get_method_spec(name).get_class()

def list_methods(*, architecture: Optional[Architecture]=None, hardware: Optional[Hardware]=None, supports_regression: Optional[bool]=None, supports_classification: Optional[bool]=None, supports_hpo: Optional[bool]=None) -> List[MethodSpec]:
    """List registered methods, optionally filtered by capability.

    Each filter is applied only if the kwarg is non-None.
    """
    out: List[MethodSpec] = []
    for spec in METHOD_REGISTRY.values():
        if architecture is not None and spec.architecture != architecture:
            continue
        if hardware is not None and spec.hardware != hardware:
            continue
        if supports_regression is not None and spec.supports_regression != supports_regression:
            continue
        if supports_classification is not None and spec.supports_classification != supports_classification:
            continue
        if supports_hpo is not None and spec.supports_hpo != supports_hpo:
            continue
        out.append(spec)
    return out

def deep_method_names() -> List[str]:
    """All deep-method names, in registration order. Used for argparse choices."""
    return [s.name for s in _METHODS_DEEP]

def classical_method_names() -> List[str]:
    """All classical-method names, in registration order. Used for argparse choices."""
    return [s.name for s in _METHODS_CLASSICAL]

def all_method_names() -> List[str]:
    return deep_method_names() + classical_method_names()

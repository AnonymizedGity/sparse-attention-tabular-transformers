"""Shared sparse-attention utilities for TALENT transformer models.

The helpers in this module deliberately operate only on already-computed
attention logits.  Tokenization, Q/K/V projections, masking, dropout and value
aggregation stay in the individual model implementations.
"""

from __future__ import annotations

import math
import typing as ty

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


NORMALIZERS = {"softmax", "entmax"}
ENTMAX_BACKENDS = {"dense", "triton"}


def entmax_head_layout(
    n_layers: int, n_heads: int, entmax_ratio: float
) -> ty.Tuple[ty.Tuple[bool, ...], ...]:
    """Cascade a total head budget across layers, favoring the middle.

    Round the requested fraction to the nearest whole layer/head pair (half
    rounds up). Rank each head slot by (head + 0.5) * (1 + center distance).
    This activates outer layers before filling the central layers. Ties favor
    smaller center distance, then the later layer, then lower head indices.
    The endpoint 1 retains all-Entmax behavior.
    """
    if n_layers < 1 or n_heads < 1:
        raise ValueError("n_layers and n_heads must be positive")
    if not math.isfinite(entmax_ratio) or not 0.0 <= entmax_ratio <= 1.0:
        raise ValueError("entmax_ratio must be finite and in [0, 1]")
    count = math.floor(entmax_ratio * n_layers * n_heads + 0.5)
    center = (n_layers - 1) / 2
    slots = sorted(
        ((layer_idx, head_idx) for layer_idx in range(n_layers) for head_idx in range(n_heads)),
        key=lambda slot: (
            (slot[1] + 0.5) * (1 + abs(slot[0] - center)),
            abs(slot[0] - center), -slot[0], slot[1],
        ),
    )
    masks = [[False] * n_heads for _ in range(n_layers)]
    for layer_idx, head_idx in slots[:count]:
        masks[layer_idx][head_idx] = True
    return tuple(tuple(mask) for mask in masks)


def hybrid_head_counts(n_layers: int, n_heads: int, entmax_ratio: float) -> ty.List[int]:
    return [sum(mask) for mask in entmax_head_layout(n_layers, n_heads, entmax_ratio)]


def _validate_alpha_bounds(alpha_min: float, alpha_max: float, alpha_init: float) -> None:
    if not alpha_min < alpha_max:
        raise ValueError("alpha_min must be smaller than alpha_max")
    if not alpha_min < alpha_init < alpha_max:
        raise ValueError("alpha_init must lie strictly between alpha_min and alpha_max")


class GlobalEntmaxMixin:
    """Own bounded Entmax alpha parameters at the requested granularity."""

    attention_normalizer: str
    entmax_alpha: float
    learnable_alpha: bool
    alpha_min: float
    alpha_max: float
    alpha_granularity: str
    n_alpha_layers: int
    n_alpha_heads: int
    entmax_backend: str
    attention_temperature: float
    entmax_ratio: float
    alpha_raw: ty.Optional[nn.Parameter]

    def _configure_global_entmax(
        self,
        *,
        attention_normalizer: str,
        entmax_alpha: float,
        learnable_alpha: bool,
        alpha_min: float,
        alpha_max: float,
        alpha_init: float,
        entmax_backend: str,
        attention_temperature: float,
        alpha_granularity: str = "global",
        n_layers: int = 1,
        n_heads: int = 1,
        entmax_ratio: float = 1.0,
        allowed_backends: ty.Collection[str] = ENTMAX_BACKENDS,
    ) -> None:
        if attention_normalizer not in NORMALIZERS:
            raise ValueError(
                f"Unknown attention_normalizer={attention_normalizer!r}; "
                f"expected one of {sorted(NORMALIZERS)}"
            )
        if entmax_backend not in allowed_backends:
            raise ValueError(
                f"Unknown entmax_backend={entmax_backend!r}; "
                f"expected one of {sorted(allowed_backends)}"
            )
        if attention_temperature <= 0:
            raise ValueError("attention_temperature must be positive")
        if not 1.0 < entmax_alpha <= 3.0:
            raise ValueError("entmax_alpha must be in (1, 3]")
        _validate_alpha_bounds(alpha_min, alpha_max, alpha_init)
        if learnable_alpha and attention_normalizer != "entmax":
            raise ValueError("learnable_alpha requires attention_normalizer='entmax'")
        if learnable_alpha and entmax_backend not in {"dense", "triton"}:
            raise ValueError(
                "learnable alpha requires a differentiable dense or Triton backend"
            )
        if alpha_granularity not in {"global", "layer", "head"}:
            raise ValueError(
                "alpha_granularity must be one of: global, layer, head"
            )
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        if n_heads < 1:
            raise ValueError("n_heads must be positive")

        self.attention_normalizer = attention_normalizer
        self.entmax_alpha = float(entmax_alpha)
        self.learnable_alpha = bool(learnable_alpha)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.alpha_granularity = alpha_granularity
        self.n_alpha_layers = int(n_layers)
        self.n_alpha_heads = int(n_heads)
        self.entmax_backend = entmax_backend
        self.attention_temperature = float(attention_temperature)
        self.entmax_ratio = float(entmax_ratio)
        self._entmax_head_masks = entmax_head_layout(
            self.n_alpha_layers, self.n_alpha_heads,
            self.entmax_ratio,
        )
        if attention_normalizer == "softmax":
            self._entmax_head_masks = tuple(
                (False,) * self.n_alpha_heads for _ in range(self.n_alpha_layers)
            )

        if learnable_alpha:
            p0 = (alpha_init - alpha_min) / (alpha_max - alpha_min)
            rho0 = math.log(p0 / (1.0 - p0))
            shape = {
                "global": (),
                "layer": (self.n_alpha_layers,),
                # A head is local to an attention layer, so this creates one
                # independently learned alpha for every layer/head pair.
                "head": (self.n_alpha_layers, self.n_alpha_heads),
            }[alpha_granularity]
            self.alpha_raw = nn.Parameter(torch.full(shape, rho0))
        else:
            self.alpha_raw = None

    def get_alpha(self, layer_idx: ty.Optional[int] = None) -> ty.Union[float, Tensor]:
        if self.learnable_alpha:
            assert self.alpha_raw is not None
            alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(
                self.alpha_raw
            )
            if self.alpha_granularity == "global":
                return alpha
            if layer_idx is None:
                raise ValueError(
                    f"layer_idx is required for {self.alpha_granularity}-wise alpha"
                )
            if not 0 <= layer_idx < self.n_alpha_layers:
                raise IndexError(
                    f"alpha layer index {layer_idx} is outside "
                    f"[0, {self.n_alpha_layers})"
                )
            return alpha[layer_idx]
        return self.entmax_alpha

    def get_alpha_values(self) -> ty.Dict[str, float]:
        if not any(any(mask) for mask in self._entmax_head_masks):
            return {}
        if not self.learnable_alpha or self.alpha_granularity == "global":
            alpha = self.get_alpha()
            value = alpha.detach().item() if isinstance(alpha, Tensor) else float(alpha)
            return {"alpha_global": value}

        values: ty.Dict[str, float] = {}
        for layer_idx in range(self.n_alpha_layers):
            mask = self.get_entmax_head_mask(layer_idx)
            if not any(mask):
                continue
            alpha = ty.cast(Tensor, self.get_alpha(layer_idx))
            if self.alpha_granularity == "layer":
                values[f"alpha_layer_{layer_idx}"] = alpha.detach().item()
            else:
                for head_idx, head_alpha in enumerate(alpha):
                    if not mask[head_idx]:
                        continue
                    values[f"alpha_layer_{layer_idx}_head_{head_idx}"] = (
                        head_alpha.detach().item()
                    )
        return values

    def get_entmax_head_mask(self, layer_idx: int) -> ty.Tuple[bool, ...]:
        return self._entmax_head_masks[layer_idx]

    def get_entmax_layout(self) -> ty.Dict[str, ty.Any]:
        total = self.n_alpha_layers * self.n_alpha_heads
        count = sum(sum(mask) for mask in self._entmax_head_masks)
        return {
            "allocation_policy": "cascade_middle_v1",
            "entmax_ratio": self.entmax_ratio,
            "realized_entmax_ratio": count / total,
            "entmax_heads": count,
            "total_heads": total,
            "heads_per_layer": [sum(mask) for mask in self._entmax_head_masks],
            "head_masks": [list(mask) for mask in self._entmax_head_masks],
        }

    def enable_attention_diagnostics(self, enabled: bool = True) -> None:
        """Capture only the next/latest attention matrices when explicitly enabled."""
        for module in ty.cast(nn.Module, self).modules():
            if getattr(module, "_captures_attention", False):
                module._capture_attention = enabled
                if not enabled:
                    module._last_attention_weights = None
                    module._last_allowed_mask = None

    def get_attention_diagnostics(self) -> ty.Dict[str, ty.Any]:
        records = []
        for name, module in ty.cast(nn.Module, self).named_modules():
            weights = getattr(module, "_last_attention_weights", None)
            if weights is None:
                continue
            record = summarize_attention(
                weights,
                allowed_mask=getattr(module, "_last_allowed_mask", None),
            )
            record["module"] = name
            role = getattr(module, "attention_role", None)
            if role is not None:
                record["role"] = role
            head_mask = getattr(module, "entmax_head_mask", None)
            if head_mask is not None:
                record["entmax_head_mask"] = list(head_mask)
            records.append(record)
        return {
            **self.get_alpha_values(), "attention": records,
            "entmax_layout": self.get_entmax_layout(),
        }


def init_attention_capture(module: nn.Module) -> None:
    module._captures_attention = True
    module._capture_attention = False
    module._last_attention_weights = None
    module._last_allowed_mask = None


def capture_attention(
    module: nn.Module,
    attention_weights: Tensor,
    *,
    allowed_mask: ty.Optional[Tensor] = None,
) -> None:
    if not getattr(module, "_capture_attention", False):
        return
    module._last_attention_weights = attention_weights.detach()
    module._last_allowed_mask = (
        None if allowed_mask is None else allowed_mask.detach().to(dtype=torch.bool)
    )


def summarize_attention(
    attention_weights: Tensor,
    *,
    allowed_mask: ty.Optional[Tensor] = None,
) -> ty.Dict[str, float]:
    """Compute compact diagnostics from a captured pre-dropout attention tensor."""
    weights = attention_weights.detach()
    positive = weights > 0
    entropy = -(torch.where(positive, weights.log(), torch.zeros_like(weights)) * weights)
    result = {
        "zero_fraction": (weights == 0).float().mean().item(),
        "effective_support": positive.sum(dim=-1).float().mean().item(),
        "attention_entropy": entropy.sum(dim=-1).mean().item(),
    }

    if allowed_mask is None:
        result["normalized_effective_support"] = (
            positive.float().mean(dim=-1).mean().item()
        )
        return result

    allowed = allowed_mask
    while allowed.ndim < weights.ndim:
        allowed = allowed.unsqueeze(0)
    allowed = allowed.expand_as(weights)
    allowed_count = allowed.sum().clamp_min(1)
    active_allowed = positive & allowed
    allowed_per_query = allowed.sum(dim=-1).clamp_min(1)
    support_per_query = active_allowed.sum(dim=-1)

    result.update(
        {
            "structural_sparsity": (~allowed).float().mean().item(),
            "learned_zero_fraction": (((weights == 0) & allowed).sum() / allowed_count).item(),
            "normalized_effective_support": (
                support_per_query / allowed_per_query
            ).float().mean().item(),
            "final_effective_sparsity": (1.0 - active_allowed.float().mean()).item(),
        }
    )
    return result


def normalize_attention(
    scores: Tensor,
    *,
    normalizer: str,
    alpha: ty.Union[float, Tensor],
    backend: str,
    temperature: float = 1.0,
    head_mask: ty.Optional[ty.Sequence[bool]] = None,
) -> Tensor:
    """Normalize attention logits along their last dimension."""
    if temperature <= 0:
        raise ValueError("attention_temperature must be positive")
    if normalizer == "entmax" and head_mask is not None and not all(head_mask):
        if not head_mask:
            raise ValueError("head_mask must contain at least one head")
        if not any(head_mask):
            return F.softmax(scores / temperature, dim=-1)
        n_heads = len(head_mask)
        if scores.ndim == 4 and scores.shape[1] == n_heads:
            per_head_scores = scores
        elif scores.ndim == 3 and scores.shape[0] % n_heads == 0:
            per_head_scores = scores.reshape(-1, n_heads, *scores.shape[1:])
        else:
            raise ValueError("head_mask does not match the attention score shape")
        entmax_heads = [i for i, selected in enumerate(head_mask) if selected]
        softmax_heads = [i for i, selected in enumerate(head_mask) if not selected]
        if isinstance(alpha, Tensor) and alpha.ndim == 1:
            if alpha.shape[0] != n_heads:
                raise ValueError("Per-head alpha does not match head_mask")
            alpha = alpha[entmax_heads]
        result = torch.empty_like(per_head_scores)
        result[:, entmax_heads] = normalize_attention(
            per_head_scores[:, entmax_heads].contiguous(),
            normalizer="entmax", alpha=alpha, backend=backend,
            temperature=temperature,
        )
        result[:, softmax_heads] = F.softmax(
            per_head_scores[:, softmax_heads] / temperature, dim=-1
        )
        return result.reshape_as(scores)
    scores = scores / temperature

    if normalizer == "softmax":
        return F.softmax(scores, dim=-1)
    if normalizer != "entmax":
        raise ValueError(f"Unknown attention normalizer: {normalizer!r}")

    if backend == "dense":
        try:
            from entmax import entmax_bisect
        except ImportError as exc:  # pragma: no cover - environment failure
            raise ImportError(
                "Dense entmax requires the 'entmax' package. Install it with "
                "`python -m pip install entmax`."
            ) from exc
        if isinstance(alpha, Tensor) and alpha.ndim == 1:
            n_heads = alpha.shape[0]
            if scores.ndim == 4 and scores.shape[1] == n_heads:
                alpha = alpha.view(1, n_heads, 1, 1)
            elif scores.ndim == 3 and scores.shape[0] % n_heads == 0:
                batch_size = scores.shape[0] // n_heads
                alpha = (
                    alpha.unsqueeze(0)
                    .expand(batch_size, -1)
                    .reshape(batch_size * n_heads, 1, 1)
                )
            else:
                raise ValueError(
                    "Per-head alpha does not match the attention score shape: "
                    f"alpha={tuple(alpha.shape)}, scores={tuple(scores.shape)}"
                )
        return entmax_bisect(scores, alpha=alpha, dim=-1, n_iter=50)

    if backend == "triton":
        if not scores.is_cuda:
            raise RuntimeError("The Triton entmax backend requires CUDA tensors")
        if isinstance(alpha, Tensor):
            try:
                from .triton_entmax import runtime_alpha_entmax
            except (ImportError, OSError) as exc:  # pragma: no cover - platform dependent
                raise ImportError(
                    "The learnable Triton backend requires a working Triton/CUDA "
                    "runtime. Use entmax_backend='dense' on unsupported platforms."
                ) from exc
            return runtime_alpha_entmax(scores, alpha)
        try:
            from adasplash import triton_entmax
        except (ImportError, OSError) as exc:  # pragma: no cover - platform dependent
            raise ImportError(
                "The Triton backend requires AdaSplash and a working Triton/CUDA "
                "runtime. Use entmax_backend='dense' on unsupported platforms."
            ) from exc
        alpha_value = alpha.detach().item() if isinstance(alpha, Tensor) else float(alpha)
        return triton_entmax(scores.contiguous(), alpha=alpha_value)

    raise ValueError(f"Unknown entmax backend: {backend!r}")

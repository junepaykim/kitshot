"""Windows ROCm attention for the denoising blocks shared by both SDXL pipelines.

Import after `gpu.prepare_environment()`. The processors keep Diffusers' projections,
normalization and IP-Adapter mask handling. A thread-local torch mode intercepts their
final SDPA handoff, leaving other processors and model components alone.
"""

from __future__ import annotations

import logging
from functools import wraps
from math import prod
from typing import TYPE_CHECKING, Any

import torch
from diffusers.models.attention_processor import AttnProcessor2_0, IPAdapterAttnProcessor2_0
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from kitshot.render.rocm_probe import is_dispatch_refusal

if TYPE_CHECKING:
    from kitshot.render.rocm_attention import RocmAttentionPolicy

logger = logging.getLogger("kitshot")

# Bound the number of FP32 scores per call (32 MiB per score matrix for SDXL).
_MATH_SCORE_ELEMENTS = 8 * 1024 * 1024


def _sliced_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
    dropout: float,
    causal: bool,
) -> torch.Tensor:
    """Evaluate the full key sequence in bounded query slices, without an SDPA backend."""
    rows = max(1, _MATH_SCORE_ELEMENTS // max(1, prod(query.shape[:-2]) * key.shape[-2]))
    dtype = torch.float32 if query.dtype in (torch.float16, torch.bfloat16) else query.dtype
    scale = query.shape[-1] ** -0.25
    keys = key.transpose(-2, -1).to(dtype) * scale
    values = value.to(dtype)
    output = query.new_empty((*query.shape[:-1], value.shape[-1]))
    key_positions = torch.arange(key.shape[-2], device=query.device) if causal else None
    for start in range(0, query.shape[-2], rows):
        end = min(start + rows, query.shape[-2])
        scores = (query[..., start:end, :].to(dtype) * scale) @ keys
        if key_positions is not None:
            query_positions = torch.arange(start, end, device=query.device)
            scores.masked_fill_(key_positions > query_positions[:, None], -torch.inf)
        if mask is not None:
            slice_mask = mask
            if mask.ndim >= 2 and mask.shape[-2] != 1:
                slice_mask = mask[..., start:end, :]
            if slice_mask.dtype == torch.bool:
                scores.masked_fill_(~slice_mask, -torch.inf)
            else:
                scores.add_(slice_mask)
        # Match SDPA's zero output for a fully masked query, without suppressing NaNs
        # from unrelated arithmetic.
        fully_masked = scores.isneginf().all(dim=-1, keepdim=True) if mask is not None else None
        if fully_masked is not None:
            scores.masked_fill_(fully_masked, 0)
        weights = scores.softmax(dim=-1)
        if fully_masked is not None:
            weights.masked_fill_(fully_masked, 0)
        if dropout:
            weights = F.dropout(weights, p=dropout)
        output[..., start:end, :] = weights @ values
    return output


class _RocmSdpa(TorchFunctionMode):
    def __init__(self, policy: RocmAttentionPolicy | None) -> None:
        self._policy = policy

    def __torch_function__(
        self, func: Any, types: tuple[type, ...], args: tuple = (), kwargs: dict | None = None
    ) -> Any:
        if func is F.scaled_dot_product_attention:
            return self._attention(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))

    def _attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if self._policy is not None and attn_mask is None and not dropout_p and not is_causal:
            query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
            with self._policy.kernel(torch, query, key, value) as accelerated:
                if accelerated:
                    try:
                        return F.scaled_dot_product_attention(
                            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
                        )
                    except RuntimeError as exc:
                        # Torch can still reject a shape before launching. Device faults,
                        # including asynchronous faults surfaced here, must reach the worker.
                        if not is_dispatch_refusal(exc):
                            raise

        return _sliced_attention(query, key, value, attn_mask, dropout_p, is_causal)


class _RocmAttnProcessor(AttnProcessor2_0):
    def __init__(self, policy: RocmAttentionPolicy) -> None:
        super().__init__()
        self._sdpa = _RocmSdpa(policy)

    @wraps(AttnProcessor2_0.__call__)
    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        with self._sdpa:
            return super().__call__(*args, **kwargs)


class _RocmIPAdapterProcessor(IPAdapterAttnProcessor2_0):
    def __init__(
        self, original: IPAdapterAttnProcessor2_0, policy: RocmAttentionPolicy | None
    ) -> None:
        # Register the loaded modules under their original names. No weights are allocated,
        # copied or reloaded, and Diffusers still recognizes this processor for scale updates.
        torch.nn.Module.__init__(self)
        self.hidden_size = original.hidden_size
        self.cross_attention_dim = original.cross_attention_dim
        self.num_tokens = original.num_tokens
        self.scale = original.scale
        self.to_k_ip = original.to_k_ip
        self.to_v_ip = original.to_v_ip
        self.training = original.training
        self._sdpa = _RocmSdpa(policy)

    @wraps(IPAdapterAttnProcessor2_0.__call__)
    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        with self._sdpa:
            return super().__call__(*args, **kwargs)


class SdxlRocmAttention:
    def __init__(self, pipe: Any, policy: RocmAttentionPolicy) -> None:
        original = dict(pipe.unet.attn_processors)
        self._original = (
            original if all(type(p) is AttnProcessor2_0 for p in original.values()) else None
        )
        self._policy = policy if self._original is not None and policy.backends else None
        if self._policy is not None:
            pipe.unet.set_attn_processor(
                {name: _RocmAttnProcessor(self._policy) for name in original}
            )
        else:
            if policy.backends:
                logger.warning(
                    "Using sliced attention because the SDXL UNet has an unrecognized attention processor."
                )
            pipe.enable_attention_slicing("auto")

    @property
    def slicing(self) -> bool:
        """Whether the UNet uses Diffusers slicing instead of scoped SDPA."""
        return self._policy is None

    def prepare_adapter_load(self, unet: Any) -> None:
        # Diffusers instantiates each plain self-attention processor with no args and
        # uses its original type to select the cross-attention processor.
        if self._original is None:
            unet.set_attention_slice(None)
        else:
            unet.set_attn_processor(dict(self._original))

    def install_adapter(self, unet: Any, plain_processors: dict[str, Any]) -> None:
        processors = dict(unet.attn_processors)
        for name, plain in plain_processors.items():
            loaded = processors[name]
            if type(loaded) is IPAdapterAttnProcessor2_0:
                processors[name] = _RocmIPAdapterProcessor(loaded, self._policy)
            elif type(loaded) is AttnProcessor2_0:
                processors[name] = plain
            else:
                raise RuntimeError(
                    f"Unsupported SDXL IP-Adapter attention processor {type(loaded).__name__} "
                    f"at {name}"
                )
        # The projection's own attention is outside the denoising blocks and stays on
        # the worker's conservative defaults.
        unet.set_attn_processor(processors)

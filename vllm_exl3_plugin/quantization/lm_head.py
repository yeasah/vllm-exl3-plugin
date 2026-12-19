"""EXL3 method for a quantized `lm_head`.

EXL3 quantizes the output projection too, at `head_bits` (usually 6). That is
invisible on tied-embedding models -- vLLM skips `lm_head.*` outright -- but
every EXL3 repo from ~v0.0.12 onward sets `head_bits`, and models above ~3B
rarely tie, so this covers most of the modern checkpoint ecosystem.

`ParallelLMHead` subclasses `VocabParallelEmbedding`, not `LinearBase`, so it
needs its own method class. Two things differ from the linear case:

1. **The weight loader.** `VocabParallelEmbedding` passes its own v1-style
   `weight_loader(param, loaded_weight)` rather than `weight_loader_v2`, and
   that loader assumes a preallocated tensor it can `narrow` along a vocab
   dimension -- which an EXL3 trellis (tile-granular, with its own padding) is
   not. We substitute a loader that just stores, the same way the GGUF plugin
   substitutes `_gguf_embedding_weight_loader`.

2. **Two independent vocab paddings.** vLLM pads the vocabulary up to a multiple
   of 64 (`num_embeddings_padded`); exllamav3 padded the output dimension up to
   a multiple of 128 before quantizing. Both can exceed `org_vocab_size`, and
   they need not agree. EXL3's padded rows hold quantization *noise*, not zeros,
   so they are trimmed off and the result is zero-padded to whatever vLLM asked
   for -- matching the convention `VocabParallelEmbedding.weight_loader` uses
   for unquantized heads, where padding rows are explicitly zero-filled.
"""

from __future__ import annotations

import torch
from torch.nn import Parameter

from .. import format, ops, tp
from .linear import EXL3LinearMethod, EXL3Parameter, stored_dtype


def _lm_head_weight_loader(param: EXL3Parameter, loaded_weight: torch.Tensor) -> None:
    """`VocabParallelEmbedding` calls weight loaders with two positional args.

    Under tensor parallelism this also takes the rank's slice of the vocabulary,
    which is an output-dimension (column) split like any other -- `svh` and the
    trellis sliced, `suh` replicated.

    The plugin pads the vocabulary so every slice is whole Hadamard blocks
    (`format.vocab_padding`), which can carry the last rank's slice past the
    stored head. The missing blocks are filled with zeros: `svh` is applied
    after everything else (`tp.py`), so a zero `svh` makes those outputs exactly
    zero whatever the trellis decodes to, and they lie past the real vocabulary,
    where `apply()` trims anyway.
    """
    t = param._take_column(loaded_weight, param.column_shard_size, param.tp_rank)
    if param.tp_size > 1 and param.role == tp.ROLE_TRELLIS:
        short = param.column_shard_size // format.TILE - t.shape[1]
        if short > 0:
            t = torch.nn.functional.pad(t, (0, 0, 0, short))
    elif param.tp_size > 1 and param.role == tp.ROLE_SVH:
        short = param.column_shard_size - t.shape[0]
        if short > 0:
            t = torch.nn.functional.pad(t, (0, short))
    param.store(t)


class EXL3LMHeadMethod(EXL3LinearMethod):
    """Quantized output projection. Shares the linear method's dequantization."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size

        # The rank's slice of the vocabulary. vLLM has already worked out the
        # boundaries; `padded_*` are the ones to cut the stored tensor on, since
        # the checkpoint covers the padded vocabulary.
        indices = layer.shard_indices
        first = indices.padded_org_vocab_start_index
        last = indices.padded_org_vocab_end_index
        tp_size = getattr(layer, "tp_size", 1)
        if tp_size > 1:
            # Same rule as every other output split: a slice that is not a whole
            # number of Hadamard blocks is silently wrong, not an error.
            format.check_vocab_split((last - first) * tp_size, tp_size)

        # The layer's own weight_loader cannot drive EXL3's layout; see module
        # docstring. Deliberately dropped rather than wrapped.
        extra_weight_attrs.pop("weight_loader", None)

        device = torch.empty(0).device
        for name in self.quant_config.stored_tensor_names():
            layer.register_parameter(
                name,
                EXL3Parameter(
                    dtype=stored_dtype(name),
                    num_shards=1,
                    device=device,
                    weight_loader=_lm_head_weight_loader,
                    role=tp.role_of(name),
                    column_shard_size=last - first,
                ),
            )

        layer.exl3_input_size = input_size_per_partition
        layer.exl3_output_sizes = list(output_partition_sizes)
        layer.exl3_params_dtype = params_dtype
        # Rows of this rank's slice that are real vocabulary rather than
        # padding. At TP=1 this is just the whole vocabulary.
        layer.exl3_real_rows = (
            indices.org_vocab_end_index - indices.org_vocab_start_index
        )
        layer.exl3_vocab_slice = last - first

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        names = self.quant_config.stored_tensor_names()
        params = {name: getattr(layer, name) for name in names}

        trellis = self._shard(params, "trellis", 0, layer)
        suh = self._shard(params, "suh", 0, layer)
        svh = self._shard(params, "svh", 0, layer)

        bits = format.bits_from_trellis_shape(trellis.shape, "mul1" in params)
        stored_in, stored_out = format.dims_from_trellis_shape(trellis.shape)
        # At TP=1 nothing was sliced and the checkpoint is sized against the
        # real vocabulary; at TP>1 the loader already cut this rank's slice.
        expected = (
            layer.org_vocab_size
            if getattr(layer, "tp_size", 1) == 1
            else layer.exl3_vocab_slice
        )
        self._check_shapes(layer, 0, stored_in, stored_out, expected, suh, svh)

        target = layer.num_embeddings_per_partition
        if layer.exl3_real_rows > target:
            raise format.EXL3FormatError(
                f"lm_head slice has {layer.exl3_real_rows} real vocabulary rows "
                f"but vLLM allocated only {target}"
            )

        if self.quant_config.dequantize:
            weight = ops.dense_weight(
                trellis, suh, svh, bits, "mcg" in params, "mul1" in params
            )
            weight = weight[: layer.exl3_real_rows, : layer.exl3_input_size]
            if weight.shape[0] < target:
                # Zero rows produce zero logits, which `_get_logits` then slices
                # off at org_vocab_size anyway.
                weight = torch.nn.functional.pad(
                    weight, (0, 0, 0, target - weight.shape[0])
                )
            layer.register_parameter(
                "exl3_weight",
                Parameter(
                    weight.to(layer.exl3_params_dtype).contiguous(),
                    requires_grad=False,
                ),
            )
        else:
            self._store_quantized(layer, [(trellis, suh, svh, bits)])

        for param in params.values():
            param.release()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.quant_config.dequantize:
            return torch.nn.functional.linear(x, layer.exl3_weight, bias)

        logits = ops.exl3_mm(
            x,
            layer.exl3_trellis_0,
            layer.exl3_suh_0,
            layer.exl3_svh_0,
            self.mcg,
            self.mul1,
        )
        # The kernel always writes exllamav3's padded vocabulary width. vLLM
        # expects its own (`num_embeddings_per_partition`), and the two round
        # differently: 128 vs 64. Trim or zero-extend to match, keeping the
        # rows beyond the real vocabulary at zero rather than leaving EXL3's
        # padding noise in place.
        target = layer.num_embeddings_per_partition
        real = layer.exl3_real_rows
        if logits.shape[-1] != target or real < target:
            logits = logits[..., :real]
            if real < target:
                logits = torch.nn.functional.pad(logits, (0, target - real))
        if bias is not None:
            logits = logits + bias
        return logits

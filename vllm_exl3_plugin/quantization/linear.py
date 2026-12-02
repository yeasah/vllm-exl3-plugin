"""EXL3 linear method.

Weights stay quantized: `process_weights_after_loading` keeps the trellis
resident and `apply` calls `ops.exl3_mm`, which decodes inside the kernel.

Phase 0's dequantize-at-load strategy is still here behind
`EXL3_DEQUANTIZE=1`. It is a transcription of exllamav3's own
dequantization, which makes it the reference the fused path is checked against
-- running the same prompts both ways separates a kernel bug from a plumbing
bug. It costs the entire memory saving, so it is opt-in.

The one structural decision here that is *not* provisional: merged linears keep
one sub-tensor per shard instead of a single concatenated tensor. EXL3 assigns
bit widths per tensor, and mixed-bpw checkpoints really do use different widths
for q, k and v inside one layer (turboderp/Llama-3.2-1B-Instruct-exl3 at 3.5bpw
has q=4, k=5, v=5 bits in every layer). Different K means a different trellis
last dimension, so there is no concatenated representation to build, and
exllamav3's own pointer-table kernel (`exl3_mgemm`, via `MultiLinear`) asserts
equal K across its inputs. Fused QKV therefore has to be N launches plus a
concat, at every phase.
"""

from __future__ import annotations

import torch
from torch.nn import Parameter
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.model_executor.utils import set_weight_attrs

from .. import format, ops, tp
from .. import cpu_offload
from ..log import init_logger

logger = init_logger(__name__)

#: One warning per process is enough; every layer would otherwise repeat it.
_TP_WARNED = False


def stored_dtype(name: str) -> torch.dtype | None:
    """The dtype an EXL3 sub-tensor is stored in, or None for a name the format does not define."""
    dtype = format.STORED_DTYPES.get(name)
    return getattr(torch, dtype) if dtype else None


class EXL3Parameter(BasevLLMParameter):
    """Placeholder that collects one EXL3 sub-tensor per output shard.

    EXL3 tensors cannot be preallocated the way vLLM's parameter classes expect:
    the trellis shape depends on a per-tensor bit width that is only known once
    the tensor has been seen. So this parameter allocates nothing and simply
    records what the loader hands it, keyed by shard. The four `load_*` entry
    points are the whole weight_loader_v2 protocol; each one just stores.
    """

    # An EXL3 tensor has no single output dimension in consistent units --
    # trellis tile-granular on dim 1, svh element-granular on dim 0, suh not
    # splittable at all -- so vLLM cannot narrow one for us. Declared rather
    # than inherited so the intent survives a change to the base default.
    handles_fused_shards: bool = True

    # Offload placement, read by `cpu_offload.place` at store time. Off unless
    # the owning method opts in: lm_head and the embedding table build these
    # too, and were never offloaded.
    exl3_offloadable: bool = False
    exl3_prefix: str = ""
    exl3_name: str = ""

    def __new__(cls, dtype: torch.dtype | None = None, **kwargs):
        # An empty placeholder, but of the stored tensor's dtype: with data=None it would take the
        # model dtype (bf16), and vLLM 0.32's loader warns about every trellis, scale and codebook
        # marker loaded into it (nothing is cast; the store below keeps the loaded tensor)
        return super().__new__(cls, data=torch.empty(0, dtype=dtype) if dtype else None)

    def __init__(
        self,
        num_shards: int,
        device: torch.device,
        weight_loader,
        role: str = tp.ROLE_SCALAR,
        column_shard_size: int | None = None,
        row_shard_size: int | None = None,
        output_partition_sizes: list[int] | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__(data=None, weight_loader=weight_loader)
        self.num_shards = num_shards
        self.exl3_device = device
        self.shards: dict[int, torch.Tensor] = {}
        # Which EXL3 sub-tensor this is, which decides how it slices under
        # tensor parallelism (see tp.py).
        self.role = role
        self.column_shard_size = column_shard_size
        self.row_shard_size = row_shard_size
        # Needed only for checkpoints that fuse several of this layer's output
        # shards into one stored tensor; see `_load_fused`.
        self.output_partition_sizes = output_partition_sizes or []

    def store(self, loaded_weight: torch.Tensor, shard_id=0) -> None:
        index = self._shard_id_as_int(shard_id)
        # The loader hands us mmapped CPU tensors; nothing else will move these
        # onto the device, because we never allocated a device-resident param.
        # Offloaded tensors go from there straight to pinned host memory.
        self.shards[index] = cpu_offload.place(self, loaded_weight)

    # vLLM hands every loader the *whole* checkpoint tensor and expects the
    # parameter to take its own rank's slice, at offset `tp_rank * shard_size`
    # (see `_ColumnvLLMParameter` / `RowvLLMParameter` in vllm/parameter.py).
    # The sizes vLLM supplies are already per-rank.

    #: Set on an MLP's gate_up and down (`EXL3LinearMethod._uneven_mlp`): the intermediate is dealt in whole
    #: Hadamard blocks rather than vLLM's equal shards, and a rank's slice comes from `format.uneven_bounds`
    exl3_uneven: bool = False

    def _bounds(self, size: int, index: int) -> tuple[int, int]:
        if self.exl3_uneven:
            return format.shard_bounds(size * self.tp_size, index, self.tp_size, "MLP intermediate", uneven=True)
        return index * size, (index + 1) * size

    def _take_column(self, t: torch.Tensor, size: int | None, index: int):
        if self.tp_size == 1 or size is None:
            return t
        return tp.shard_column(self.role, t, *self._bounds(size, index))

    def _take_row(self, t: torch.Tensor, size: int | None, index: int):
        if self.tp_size == 1 or size is None:
            return t
        return tp.shard_row(self.role, t, *self._bounds(size, index))

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        self.store(self._take_column(loaded_weight, self.column_shard_size, self.tp_rank))

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor) -> None:
        self.store(self._take_row(loaded_weight, self.row_shard_size, self.tp_rank))

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs) -> None:
        shard_id = kwargs.get("shard_id", 0)
        if shard_id is None or isinstance(shard_id, tuple):
            self._load_fused(loaded_weight, shard_id)
            return
        size = kwargs.get("shard_size", self.column_shard_size)
        self.store(self._take_column(loaded_weight, size, self.tp_rank), shard_id)

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs) -> None:
        shard_id = kwargs.get("shard_id", 0)
        if shard_id is None or isinstance(shard_id, tuple):
            self._load_fused(loaded_weight, shard_id)
            return
        size = kwargs.get("shard_size", self.column_shard_size)
        # KV heads can be replicated across ranks when there are fewer of them
        # than ranks, in which case several ranks read the same slice.
        num_heads = kwargs.get("num_heads") or 1
        index = self.tp_rank if shard_id == "q" else self.tp_rank // num_heads
        self.store(self._take_column(loaded_weight, size, index), shard_id)

    def _load_fused(self, loaded_weight: torch.Tensor, shard_id) -> None:
        """One stored tensor covering several of this layer's output shards.

        Qwen3.5's linear attention is the case in point: vLLM merges
        `in_proj_qkv` and `in_proj_z` into one `in_proj_qkvz`, and its weights
        mapper hands the checkpoint's `in_proj_qkv` over as shard ids
        `(0, 1, 2)` -- three logical shards inside a single EXL3 tensor that was
        quantized as one matrix.

        Splitting it is the same operation as a tensor-parallel column split,
        and carries the same constraint: the boundaries must be whole Hadamard
        blocks, or the pieces are silently wrong. Under tensor parallelism both
        cuts apply -- once to separate the shards, once to take this rank's
        slice of each -- and they compose, because both are column splits.
        `format.fused_shard_bounds` does that arithmetic.

        `suh` and the codebook scalars are exempt: a column split leaves the
        input scale whole, so `tp.shard_column` returns them untouched and every
        shard index stores the same tensor.
        """
        if self.exl3_uneven:
            raise format.EXL3FormatError(
                "an uneven tensor-parallel split of a fused gate_up tensor is not implemented; the checkpoint "
                "stores gate and up as one matrix")
        indices = (
            list(shard_id)
            if isinstance(shard_id, tuple)
            else list(range(len(self.output_partition_sizes)))
        )
        bounds = format.fused_shard_bounds(
            self.output_partition_sizes, indices, self.tp_rank, self.tp_size
        )
        for index, first, last in bounds:
            self.store(
                tp.shard_column(self.role, loaded_weight, first, last), index
            )

    def release(self) -> None:
        self.shards.clear()
        self.data = torch.empty(0, device=self.exl3_device)


#: Activations that act on each (gate, up) channel pair alone, so an intermediate split at any whole-block
#: boundary gives the same values. Anything else may look across channels -- GeluAndMulSparse (Gemma3n) takes a
#: Gaussian top-k over the whole intermediate -- and an uneven split would change its result silently.
UNEVEN_SAFE_ACTIVATIONS = frozenset({"SiluAndMul", "GeluAndMul", "MulAndSilu"})


def check_uneven_mlps(model) -> None:
    """After the model is built and loaded: every MLP whose intermediate was split unevenly must be the plain
    pair the split assumes -- gate_up and down both split that way, and between them an activation that only
    pairs channels. Refuses the load otherwise, naming the module. Run once per load, from plugin's
    end-of-load hook; the layers cannot check this themselves, since their parent's activation does not exist
    yet when their weights are created."""
    for name, module in model.named_modules():
        gu, dn = getattr(module, "gate_up_proj", None), getattr(module, "down_proj", None)
        flags = [getattr(m, "exl3_uneven", False) for m in (gu, dn) if m is not None]
        if not any(flags):
            continue
        if len(flags) != 2 or not all(flags):
            raise format.EXL3FormatError(
                f"{name}: only one of gate_up_proj and down_proj split its intermediate unevenly, so their widths "
                f"disagree on this rank; this tensor-parallel degree is not supported for it")
        act = getattr(module, "act_fn", None)
        if type(act).__name__ not in UNEVEN_SAFE_ACTIVATIONS:
            raise format.EXL3FormatError(
                f"{name}: its MLP intermediate splits unevenly at this tensor-parallel degree, which is exact only "
                f"for an activation that acts on each channel pair alone ({', '.join(sorted(UNEVEN_SAFE_ACTIVATIONS))}); "
                f"this one is {type(act).__name__ if act is not None else 'not found (no act_fn)'}. Use a degree "
                f"whose equal shards are whole {format.HAD_BLOCK}-wide blocks")


_UNEVEN_LOGGED: set = set()


def _log_uneven(layer, tp_size: int) -> None:
    """Once per shape: which MLP widths split unevenly, and the cost"""
    key = (type(layer).__name__, tp_size)
    if key in _UNEVEN_LOGGED:
        return
    _UNEVEN_LOGGED.add(key)
    logger.info("EXL3 %s at TP=%d: the MLP intermediate splits by whole %d-wide blocks, unevenly across ranks "
                "(exact; the busiest rank sets the latency, as padding to equal shards would)",
                type(layer).__name__, tp_size, format.HAD_BLOCK)


@register_weight_loader_v2_supported_method
class EXL3LinearMethod(LinearMethodBase):
    """Linear method for EXL3-quantized checkpoints."""

    def __init__(self, quant_config):
        self.quant_config = quant_config
        names = quant_config.stored_tensor_names()
        # The kernels take the codebook as two booleans; the multiplier
        # constants are compiled in.
        self.mcg = "mcg" in names
        self.mul1 = "mul1" in names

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

        tp_size = getattr(layer, "tp_size", 1)
        uneven = tp_size > 1 and self._uneven_mlp(layer, input_size_per_partition, output_partition_sizes)
        # The parameters keep vLLM's equal sizes: their bounds arithmetic takes size x tp as the full width
        even_input, even_outputs = input_size_per_partition, list(output_partition_sizes)
        if uneven:
            # This rank's own widths: vLLM's equal shards would cut a Hadamard block
            from vllm.model_executor.layers.linear import RowParallelLinear

            rank = layer.tp_rank
            if isinstance(layer, RowParallelLinear):
                a, b = format.uneven_bounds(input_size_per_partition * tp_size, rank, tp_size, "MLP down")
                input_size_per_partition = b - a
            else:
                output_partition_sizes = [b - a for a, b in (
                    format.uneven_bounds(o * tp_size, rank, tp_size, "MLP gate_up") for o in output_partition_sizes)]
            _log_uneven(layer, tp_size)
        elif tp_size > 1:
            self._validate_tp(layer, input_size_per_partition, output_partition_sizes)

        weight_loader = extra_weight_attrs.pop("weight_loader", None)
        assert weight_loader is not None
        num_shards = len(output_partition_sizes)

        # vLLM builds the model inside a device context; picking the device up
        # from an empty allocation is how we learn where loaded shards belong.
        device = torch.empty(0).device

        for name in self.quant_config.stored_tensor_names():
            param = EXL3Parameter(
                dtype=stored_dtype(name),
                num_shards=num_shards,
                device=device,
                weight_loader=weight_loader,
                role=tp.role_of(name),
                column_shard_size=even_outputs[0],
                row_shard_size=even_input,
                output_partition_sizes=even_outputs,
            )
            # The dequantize path offloads its exl3_weight after load instead
            param.exl3_offloadable = not self.quant_config.dequantize
            param.exl3_prefix = cpu_offload.layer_prefix(layer)
            param.exl3_name = name
            param.exl3_uneven = uneven
            set_weight_attrs(param, extra_weight_attrs)
            layer.register_parameter(name, param)

        layer.exl3_uneven = uneven      # checked against the owning MLP's activation after load (check_uneven_mlps)
        layer.exl3_input_size = input_size_per_partition
        layer.exl3_output_sizes = list(output_partition_sizes)
        layer.exl3_params_dtype = params_dtype

    @staticmethod
    def _uneven_mlp(layer, input_size_per_partition, output_partition_sizes) -> bool:
        """Whether this layer is an MLP's gate_up or down whose equal shards would cut a Hadamard block but a
        whole-block split works. Only there: the intermediate passes from our gate_up through vLLM's activation
        (any even width) to our down, whose all-reduce sums hidden-sized outputs, so no vLLM code sees the
        uneven width. Attention, GDN and the vocabulary split by heads or rows that vLLM indexes; they refuse."""
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear

        prefix = cpu_offload.layer_prefix(layer)
        tp_size = layer.tp_size
        if isinstance(layer, RowParallelLinear) and prefix.endswith(".down_proj"):
            widths = [input_size_per_partition]
        elif isinstance(layer, MergedColumnParallelLinear) and prefix.endswith(".gate_up_proj"):
            widths = list(output_partition_sizes)
        else:
            return False
        try:
            kinds = [format.split_kind(w * tp_size, tp_size, uneven=True) for w in widths]
        except format.EXL3FormatError:
            return False            # not whole blocks at all: _validate_tp refuses it, naming the dimension
        return "uneven" in kinds

    @staticmethod
    def _validate_tp(layer, input_size_per_partition, output_partition_sizes) -> None:
        """Refuse a split that would cut a Hadamard block, and say so loudly.

        Only the dimension actually being split is constrained: a row-parallel
        layer splits its input, everything else splits its output. The other
        dimension can be any width EXL3 stored, including one that is not a
        multiple of 128 (exllamav3 pads storage, the model dim need not).
        """
        from vllm.model_executor.layers.linear import ReplicatedLinear, RowParallelLinear

        # A replicated layer splits nothing, but keeps the world's tp_size (its disable_tp "takes no effect"): HY4
        # Flash's 576-wide kv_a_proj_with_mqa was refused at TP=2 as if it were one rank's half of 1152
        if isinstance(layer, ReplicatedLinear):
            return
        tp_size = layer.tp_size
        if isinstance(layer, RowParallelLinear):
            format.check_tp_split(
                input_size_per_partition * tp_size, tp_size, "input dimension"
            )
        else:
            for index, out_size in enumerate(output_partition_sizes):
                format.check_tp_split(
                    out_size * tp_size, tp_size, f"output shard {index}"
                )

        global _TP_WARNED
        if tp_size > 2 and not _TP_WARNED:
            _TP_WARNED = True
            if tp_size == 8:
                logger.warning(
                    "vllm-exl3-plugin tensor parallelism is validated at TP=2 "
                    "(2x RTX 3060, vLLM 0.26.0) and TP=8 (8x RTX 3090, vLLM "
                    "0.27.1.dev0+g4bdc8a788, gemma-4-31B-it-exl3 @3.00bpw, both "
                    "eager and CUDA graphs), both token-for-token identical to "
                    "TP=1. The TP=8 check was on that one checkpoint shape -- "
                    "other checkpoints at TP=8 are not yet exercised. TP=3..7 "
                    "remain fully unexercised: the sharding arithmetic is proven "
                    "for any degree in tests/test_tp.py, but nothing has run them."
                )
            else:
                logger.warning(
                    "vllm-exl3-plugin tensor parallelism is validated at TP=2 "
                    "(2x RTX 3060, vLLM 0.26.0) and TP=8 (8x RTX 3090, gemma-4-"
                    "31B-it-exl3 @3.00bpw), both token-for-token identical to "
                    "TP=1. TP=%d is unexercised: the sharding arithmetic is "
                    "proven for any degree in tests/test_tp.py, but nothing has "
                    "run it. Compare against TP=1 before trusting the output.",
                    tp_size,
                )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        names = self.quant_config.stored_tensor_names()
        params = {name: getattr(layer, name) for name in names}
        has_mcg = "mcg" in params
        has_mul1 = "mul1" in params

        shards = []
        for index, out_size in enumerate(layer.exl3_output_sizes):
            trellis = self._shard(params, "trellis", index, layer)
            suh = self._shard(params, "suh", index, layer)
            svh = self._shard(params, "svh", index, layer)

            bits = format.bits_from_trellis_shape(trellis.shape, has_mul1)
            stored_in, stored_out = format.dims_from_trellis_shape(trellis.shape)
            self._check_shapes(
                layer, index, stored_in, stored_out, out_size, suh, svh
            )

            shards.append((trellis, suh, svh, bits))

        if self.quant_config.dequantize:
            self._store_dense(layer, shards, has_mcg, has_mul1)
        else:
            self._store_quantized(layer, shards)

        # Quantized tensors were placed as they loaded (`store`); exl3_weight
        # only exists now, so the dequantize path offloads here.
        if self.quant_config.dequantize:
            cpu_offload.register_offload(layer)

        for param in params.values():
            param.release()

    def _store_dense(self, layer, shards, has_mcg, has_mul1) -> None:
        """Phase 0's strategy: one fp16 matrix, no memory saving.

        Retained because it is a transcription of exllamav3's own
        dequantization, which makes it the reference the fused path is checked
        against. Selected by `EXL3_DEQUANTIZE=1`.
        """
        weights = []
        for (trellis, suh, svh, bits), out_size in zip(
            shards, layer.exl3_output_sizes
        ):
            weight = ops.dense_weight(trellis, suh, svh, bits, has_mcg, has_mul1)
            # exllamav3 pads both dimensions up to a multiple of 128 before
            # quantizing. Padded output columns hold quantization noise and
            # padded input rows only ever multiply zeros, so trimming both is
            # exact -- this is the same trim exllamav3's own `Linear.forward`
            # applies via `trim_padded_out`.
            weights.append(weight[:out_size, : layer.exl3_input_size])

        weight = torch.cat(weights, dim=0) if len(weights) > 1 else weights[0]
        # dense_weight is always fp16; F.linear needs it to match the
        # activations, which may be bfloat16.
        weight = weight.to(layer.exl3_params_dtype)
        layer.register_parameter(
            "exl3_weight", Parameter(weight.contiguous(), requires_grad=False)
        )

    @staticmethod
    def _store_quantized(layer, shards) -> None:
        """Keep the trellis resident and let the kernel decode on the fly.

        Registered as parameters rather than kept in a plain list so they are
        visible to `named_parameters` and stay pinned for CUDA-graph capture.
        Merged linears keep one set per shard: bit widths differ per tensor, so
        there is nothing to concatenate (see module docstring).
        """
        for index, (trellis, suh, svh, _bits) in enumerate(shards):
            layer.register_parameter(
                f"exl3_trellis_{index}", Parameter(trellis, requires_grad=False)
            )
            layer.register_parameter(
                f"exl3_suh_{index}", Parameter(suh, requires_grad=False)
            )
            layer.register_parameter(
                f"exl3_svh_{index}", Parameter(svh, requires_grad=False)
            )

    @staticmethod
    def _shard(params, name, index, layer):
        param = params.get(name)
        if param is None:
            raise format.EXL3FormatError(
                f"{getattr(layer, 'prefix', '<layer>')}: expected a '{name}' "
                "tensor for this EXL3 layer but the checkpoint has none"
            )
        if index not in param.shards:
            raise format.EXL3FormatError(
                f"{getattr(layer, 'prefix', '<layer>')}: no '{name}' tensor was "
                f"loaded for output shard {index} of {param.num_shards}"
            )
        return param.shards[index]

    @staticmethod
    def _check_shapes(layer, index, stored_in, stored_out, out_size, suh, svh):
        expected_in = format.pad_dim(layer.exl3_input_size)
        expected_out = format.pad_dim(out_size)
        if stored_in != expected_in or stored_out != expected_out:
            raise format.EXL3FormatError(
                f"{getattr(layer, 'prefix', None) or getattr(layer, 'exl3_prefix', '?')} shard {index}: checkpoint stores a {stored_in}x{stored_out} "
                f"EXL3 tensor, but vLLM's layer wants {layer.exl3_input_size}x"
                f"{out_size} (padded to {expected_in}x{expected_out})"
            )
        if suh.numel() != stored_in or svh.numel() != stored_out:
            raise format.EXL3FormatError(
                f"shard {index}: suh/svh lengths {suh.numel()}/{svh.numel()} do "
                f"not match trellis dimensions {stored_in}/{stored_out}"
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.quant_config.dequantize:
            return torch.nn.functional.linear(x, layer.exl3_weight, bias)

        parts = []
        for index, out_size in enumerate(layer.exl3_output_sizes):
            y = ops.exl3_mm(
                x,
                getattr(layer, f"exl3_trellis_{index}"),
                getattr(layer, f"exl3_suh_{index}"),
                getattr(layer, f"exl3_svh_{index}"),
                self.mcg,
                self.mul1,
            )
            # Trim exllamav3's output padding, which carries quantization noise
            # rather than zeros.
            parts.append(y if y.shape[-1] == out_size else y[..., :out_size])

        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if bias is not None:
            out = out + bias
        return out

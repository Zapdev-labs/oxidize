"""Native NemoChonk Nano to the ExLlamaV3 v1.7.5 HF input layout.

The source is Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked at
1871c11f1f0132a62c12be506f7b08cff56868df. Trunk and vision names follow
mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF at
bf4e3848db3bf9b91d37859f7667d2b4d107429e. That conversion omits MTP;
its names here come from ExLlamaV3 v1.7.5 (030a1bd4e710207af7d1020d59dfc69eece2b337).

Only expert stacking changes the stored tensor shapes. Write each native expert
into the destination's axis-0 slice at its numeric expert ID. Each block has
512 experts. Keep the native U8 bytes, row order, and shapes: W1 is (4096, 384)
with scale (4096, 24), W2 is (768, 2048) with scale (768, 128). Each byte holds
two E2M1 values (low nibble first); the U8 E8M0 scales cover 32 inputs each.
There is no gate/up fusion or weight transpose. For a writer that cannot stack,
ExLlamaV3 also reads per-expert weights and scales: use split_experts=True.

Keep GDP Q/K/V, convolutions, beta and decay separate. The checkpoint's GDP
K/V and their convolutions use [head, Householder step, channel] row order;
beta uses [head, step]. Keep the vision Q/K interleaved rotary pairs,
patch-merger columns in channel-major unfold order, and MTP fc input columns
in [embedding, hidden] order. No checkpoint permutation is applied.

The MTP head is one single-stream decoder block, reused for three draft
steps. The target config needs text_config.mtp_num_hidden_layers=1 and
text_config.mtp_depth=3 to enable that component.

The stock HF conversion copies BF16 weights and omits FP32 qscale_weight
sidecars. To match the native MXFP8 weight-loading path instead, pair each
sidecar with its native weight, divide each 1x32 block by its FP32 scale,
saturate to E4M3FN range and cast to E4M3FN. Emit the positive power-of-two
scale as its U8 biased exponent (1..254) under the mapped weight's
.weight_scale sibling. Do not copy raw FP32 qscale_weight into .weight_scale.
Matching that weight encoding alone does not reproduce native runtime
activation quantization.
This module maps keys and describes placement; it does not convert tensor
data, write shards, generate config/tokenizer files, or quantize EXL3 weights.
"""

import re
from dataclasses import dataclass
from functools import cache


NATIVE_REVISION = "1871c11f1f0132a62c12be506f7b08cff56868df"
NANO_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)
NUM_EXPERTS = 512
NUM_VISION_LAYERS = 30

_LANGUAGE_MODEL = "model.language_model"
_VISION_TOWER = "model.vision_tower"
_PROJECTOR = "model.multi_modal_projector"

_ROOT = {
    "tok_embeddings.weight": f"{_LANGUAGE_MODEL}.embed_tokens.weight",
    "norm.weight": f"{_LANGUAGE_MODEL}.norm.weight",
    "output.weight": "lm_head.weight",
    "wide_residual_readout.read_logit": f"{_LANGUAGE_MODEL}.wide_residual_readout.read_logit",
    "vision_encoder.ln_pre.weight": f"{_VISION_TOWER}.ln_pre.weight",
    "vision_encoder.patch_conv.weight": f"{_VISION_TOWER}.patch_conv.weight",
    "pre_mm_projector_norm.weight": f"{_PROJECTOR}.pre_mm_projector_norm.weight",
    "patch_merger.merging_layer.weight": f"{_PROJECTOR}.patch_merger.weight",
    "vision_language_adapter.w_in.weight": f"{_PROJECTOR}.w_in.weight",
    "vision_language_adapter.w_out.weight": f"{_PROJECTOR}.w_out.weight",
    "mtp_linear.weight": "mtp.fc.weight",
    "mtp_norm_e.weight": "mtp.pre_fc_norm_embedding.weight",
    "mtp_norm_h.weight": "mtp.pre_fc_norm_hidden.weight",
    "mtp_norm.weight": "mtp.norm.weight",
}

_PROJECTIONS = {
    "wq.weight": "q_proj.weight",
    "wk.weight": "k_proj.weight",
    "wv.weight": "v_proj.weight",
    "wo.weight": "o_proj.weight",
}
_GDP = {
    "decay.A_log": "A_log",
    "decay.dt_bias": "dt_bias",
    "q_conv1d.weight": "q_conv1d",
    "k_conv1d.weight": "k_conv1d",
    "v_conv1d.weight": "v_conv1d",
    "o_norm.weight": "o_norm",
    "wo_gate.weight": "o_gate_proj.weight",
    "w_beta.weight": "beta_proj.weight",
    "w_decay.weight": "decay_proj.weight",
}
_INDEXER = {
    f"indexer.{suffix}": f"indexer_{suffix}"
    for suffix in (
        "k_norm.bias",
        "k_norm.weight",
        "q_input_norm.bias",
        "q_input_norm.weight",
        "weights_proj.weight",
        "wk.weight",
        "wq_b.weight",
    )
}
_CONNECTION = {
    "reader.read_logit": "reader.read_logit",
    "writer.discount.retention_logit": "writer.retention_logit",
    "writer.write_logit": "writer.write_logit",
}
_MOE = {
    "gate.weight": "gate.weight",
    "router_biases": "router_biases",
    "routed_expert_down_proj.weight": "routed_expert_down_proj.weight",
    "routed_expert_norm.weight": "routed_expert_norm.weight",
    "routed_expert_up_proj.weight": "routed_expert_up_proj.weight",
    "shared_experts.w1.weight": "shared_w1.weight",
    "shared_experts.w2.weight": "shared_w2.weight",
    "shortcut_moe_pre_norm.weight": "shortcut_moe_pre_norm.weight",
}

_LANG_LAYER = re.compile(r"(layers|mtp_layers)\.(0|[1-9][0-9]*)\.(.+)")
_VISION_LAYER = re.compile(r"vision_encoder\.transformer\.layers\.(0|[1-9][0-9]*)\.(.+)")
_EXPERT = re.compile(r"experts\.(0|[1-9][0-9]*)\.(w[12])\.(weight|weight_scale)")


class SkipTensor(ValueError):
    """A known native sidecar that needs handling outside the stock name map."""


@dataclass(frozen=True)
class TensorPlacement:
    """A destination key, optionally with an axis-0 expert slice."""

    key: str
    expert_index: int | None = None


@dataclass(frozen=True)
class _Slot:
    block: int
    kind: str
    has_moe: bool = False


@cache
def _parse_pattern(pattern: str) -> tuple[_Slot, ...]:
    if not pattern:
        raise ValueError("hybrid layer pattern is empty")
    slots: list[_Slot] = []
    block = -1
    for index, kind in enumerate(pattern):
        if kind in "M*":
            block += 1
            slots.append(_Slot(block, kind))
        elif kind in "-E" and slots and slots[-1].kind in "M*":
            if kind == "E":
                slots[-1] = _Slot(block, slots[-1].kind, has_moe=True)
            slots.append(_Slot(block, kind))
        else:
            raise ValueError(f"invalid hybrid layer pattern slot {index}: {kind!r}")
    return tuple(slots)


def _prefixed(tail: str, namespace: str, mapping: dict[str, str]) -> str | None:
    local = tail.removeprefix(namespace)
    if local != tail and local in mapping:
        return namespace + mapping[local]
    return None


def _language_tail(
    tail: str, kind: str, has_moe: bool, mtp: bool, split_experts: bool
) -> tuple[str, int | None] | None:
    if kind in "M*":
        if tail == "attention_norm.weight":
            return tail, None
        if not mtp and (connection := _prefixed(tail, "attention_connection.", _CONNECTION)):
            return connection, None
        if tail.startswith("attention."):
            attention = tail.removeprefix("attention.")
            special = _GDP if kind == "M" else _INDEXER
            projection = _PROJECTIONS.get(attention) or special.get(attention)
            if projection is not None:
                return f"mixer.{projection}", None
    if kind == "-" or has_moe:
        if tail == "ffn_norm.weight":
            return tail, None
        if not mtp and (connection := _prefixed(tail, "ffn_connection.", _CONNECTION)):
            return connection, None
    if kind == "-" and tail in ("ffn.ffn.w1.weight", "ffn.ffn.w2.weight"):
        return tail.removeprefix("ffn."), None
    if has_moe:
        if tail in _MOE:
            return f"ffn.{_MOE[tail]}", None
        if not mtp and tail == "shortcut_moe_reader.read_logit":
            return f"ffn.{tail}", None
        if match := _EXPERT.fullmatch(tail):
            expert, projection, leaf = match.groups()
            expert_index = int(expert)
            if expert_index >= NUM_EXPERTS:
                return None
            if split_experts:
                return f"ffn.{tail}", None
            suffix = "scale" if leaf == "weight_scale" else "weight"
            return f"ffn.experts_{projection}_{suffix}", expert_index
    return None


def plan_tensor(name: str, pattern: str, *, split_experts: bool = False) -> TensorPlacement:
    """Return a destination key and optional expert slice, without reading weights.

    ``pattern`` is the native ``hybrid_layer_pattern``. A known MXFP8 sidecar
    raises ``SkipTensor``; an unrecognized name or invalid pattern raises
    ``ValueError``. If preserving MXFP8, call this on the sidecar's paired
    ``.weight`` name and construct its destination ``.weight_scale`` sibling.
    """
    slots = _parse_pattern(pattern)
    if name.endswith(".qscale_weight"):
        base_name = name.removesuffix(".qscale_weight") + ".weight"
        if _mxfp8_pair(base_name, slots):
            raise SkipTensor(f"{name}: pair with {base_name} for MXFP8, or omit for stock BF16")
        raise ValueError(f"unexpected NemoChonk MXFP8 sidecar: {name}")

    if name in _ROOT:
        return TensorPlacement(_ROOT[name])
    if match := _LANG_LAYER.fullmatch(name):
        namespace, index, tail = match.groups()
        slot_index = int(index)
        mtp = namespace == "mtp_layers"
        if mtp and slot_index == 0:
            block_base, slot = "mtp.layers", _Slot(0, "*", has_moe=True)
        elif not mtp and slot_index < len(slots):
            block_base, slot = f"{_LANGUAGE_MODEL}.layers", slots[slot_index]
        else:
            raise ValueError(f"out-of-range NemoChonk layer: {name}")
        placement = _language_tail(tail, slot.kind, slot.has_moe, mtp, split_experts)
        if placement is not None:
            local, expert_index = placement
            return TensorPlacement(f"{block_base}.{slot.block}.{local}", expert_index)
    if match := _VISION_LAYER.fullmatch(name):
        index, tail = match.groups()
        if int(index) < NUM_VISION_LAYERS:
            if tail in (
                "attention_norm.weight",
                "ffn_norm.weight",
                "feed_forward.w1.weight",
                "feed_forward.w2.weight",
                "feed_forward.w3.weight",
            ):
                return TensorPlacement(f"{_VISION_TOWER}.layers.{index}.{tail}")
            if projection := _prefixed(tail, "attention.", _PROJECTIONS):
                return TensorPlacement(f"{_VISION_TOWER}.layers.{index}.{projection}")
    raise ValueError(f"unrecognized NemoChonk tensor: {name}")


def _mxfp8_pair(base_name: str, slots: tuple[_Slot, ...]) -> bool:
    if base_name == "mtp_linear.weight":
        return True
    match = _LANG_LAYER.fullmatch(base_name)
    if match is None:
        return False
    namespace, index, tail = match.groups()
    slot_index = int(index)
    if namespace == "mtp_layers" and slot_index == 0:
        slot = _Slot(0, "*", has_moe=True)
    elif namespace == "layers" and slot_index < len(slots):
        slot = slots[slot_index]
    else:
        return False
    if slot.kind == "*" and tail.startswith("attention."):
        if tail.removeprefix("attention.") in _PROJECTIONS:
            return True
        if tail == "attention.indexer.wq_b.weight":
            return True
    if slot.kind == "-":
        return tail in ("ffn.ffn.w1.weight", "ffn.ffn.w2.weight")
    return slot.has_moe and tail in ("shared_experts.w1.weight", "shared_experts.w2.weight")


def map_tensor(name: str, pattern: str) -> str:
    """Return the canonical HF input key. Use ``plan_tensor`` to place experts."""
    return plan_tensor(name, pattern).key

# Depends on: numpy, scry.inkling_qk_math.
# Provides: NumPy-only Mini schedule, cross-pass query order and ModelOpt NVFP4 block energies.
import numpy as np

from .inkling_qk_math import qk_config


def layout(config):
    text = config.get("text_config", {})
    loop = text.get("loop_config") or {}
    quant = config.get("quantization_config", {})
    if (config.get("model_type") != "inkling2_loop"
            or text.get("model_type") != "inkling2_loop_text"
            or [loop.get(k) for k in ("core_start", "core_end", "num_passes", "gate_rank",
                                      "is_varloop")] != [6, 18, 3, 64, False]
            or [text.get(k) for k in ("num_hidden_layers", "hidden_size", "n_routed_experts",
                                      "num_experts_per_tok", "intermediate_size")] != [24,2304,128,8,1152]
            or quant.get("quant_algo") != "NVFP4" or quant.get("quant_method") != "modelopt"):
        raise ValueError("Expected the original ModelOpt NVFP4 Inkling-2-Mini or Mini-Base")
    core = list(range(6, 18))
    info = dict(model="inkling2_loop", layers=24, core=core, passes=3,
                execution=list(range(6)) + core*3 + list(range(18,24)),
                local_layers=text["local_layer_ids"], window=text["sliding_window_size"],
                vocab_size=text["unpadded_vocab_size"])
    qk = qk_config(config)
    if qk is not None:
        info["qk_neurons"] = qk
    return info


def queries(q_mlp, kv):
    if q_mlp.shape != kv.shape or q_mlp.ndim != 2 or len(kv) % 2:
        raise ValueError("Expected paired message queries")
    return dict(q=q_mlp[::2], k=kv[::2], v=kv[1::2], mlp=q_mlp[1::2])


# Each byte packs two E2M1 weights. Signs cancel in squared norms.
_values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)**2
_bytes = np.arange(256)
_energy = _values[_bytes & 7] + _values[(_bytes >> 4) & 7]
_exp, _frac = (_bytes >> 3) & 15, _bytes & 7
_scale = np.where(_exp == 0, _frac/512, np.ldexp(1 + _frac/8, _exp-7))


def expert_norms(packed, scales, outer, fused):
    """One expert at a time. w13 rows alternate gate and up."""
    if (packed.dtype != np.uint8 or scales.dtype != np.uint8 or scales.ndim != 2
            or packed.shape != (len(scales), scales.shape[1]*8) or np.any(scales >= 127)
            or not np.isfinite(outer) or outer < 0 or (fused and len(scales) % 2)):
        raise ValueError("Invalid NVFP4 blocks or scales")
    sums = _energy[packed].reshape(*scales.shape, 8).sum(axis=2)
    rows = (sums * _scale[scales]**2).sum(axis=1)
    parts = rows.reshape(-1, 2 if fused else 1).sum(axis=0)
    return (np.sqrt(parts) * outer).tolist()


def verification_core(config, report, snapshot):
    """Derive the observer targets from the checkpoint, never from the report."""
    expected = layout(config)
    if not isinstance(report, dict) or report.get("snapshot") != snapshot:
        raise ValueError("Expected the matching Inkling static report")
    for field, value in expected.items():
        if report.get(field) != value:
            raise ValueError(f"Static report disagrees with Inkling config on {field}")
    if not isinstance(report.get("core_projections"), dict):
        raise ValueError("Missing Inkling static projections")
    return expected["core"]


def check_coverage(rows, ids, start, core):
    expected = {str(i) for i in core}
    if not expected or len(rows) != len(ids):
        raise ValueError("Incomplete Inkling observer coverage")
    for position, (row, token) in enumerate(zip(rows, ids), start):
        if (row.get("position") != position or row.get("token") != token
                or set(row.get("layers", {})) != expected):
            raise ValueError(f"Incomplete Inkling observation at token {position}")

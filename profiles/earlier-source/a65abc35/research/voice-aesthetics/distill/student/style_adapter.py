# coding=utf-8
# Galatea G6: student-side 4-D continuous style entry for fine-tuning Qwen3-TTS-12Hz-1.7B-Base.
# Used by the G6 copies of the official fine-tuning scripts (dataset.py, sft_12hz.py; QwenLM/Qwen3-TTS
# finetuning/ at 022e286b) and by style_infer.py.  Design: distill/STYLE-SPACE.zh-CN.md sections 1, 6, 7.
"""Style labels, the zero-initialised style adapter, its norm penalty, adapter files and the run receipt.

Coordinates are always in the fixed order COORDS = [energy, pace_relax, breath_close, brightness].

Training labels are used exactly as given.  A label that is missing, malformed, non-finite or outside
[-1, 1] is unusable (lock check R3.P2): sft_12hz.py refuses to start on any unusable line unless
--allow_origin_fallback is given, in which case such lines are trained as the origin [0, 0, 0, 0],
logged by line index and counted in the run receipt.  Labels are never clipped in training; clipping to
the target box happens only at inference (style_infer.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import numbers
import os
from collections import Counter
from typing import Any, Dict, List, NoReturn, Optional, Sequence, Tuple

import torch
from torch import nn

LOG = logging.getLogger("g6.style")

COORDS: Tuple[str, ...] = ("energy", "pace_relax", "breath_close", "brightness")
STYLE_DIM = len(COORDS)
ORIGIN: Tuple[float, ...] = (0.0,) * STYLE_DIM
# Target box (STYLE-SPACE section 1).  Applied at inference only.
TARGET_BOX: Dict[str, Tuple[float, float]] = {
    "energy": (-1.0, 0.6),
    "pace_relax": (-0.6, 1.0),
    "breath_close": (-0.5, 0.6),
    "brightness": (-0.8, 0.7),
}
# Rejection boundary (STYLE-SPACE section 1): every training coordinate must be finite and inside it.
TRAIN_LABEL_RANGE: Tuple[float, float] = (-1.0, 1.0)
HIDDEN_DIM = 64
NORM_BOUND_RATIO = 0.5  # ||style(s)|| <= 0.5 * ||spk|| (STYLE-SPACE section 6.3)
SPEAKER_SLOT = 6  # codec-channel position of the speaker embedding (official dataset.collate_fn)
SPEAKER_ROW = 3000  # codec-embedding row the official save writes the speaker embedding into
BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
BASE_REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
OFFICIAL_CODE = {
    "repo": "QwenLM/Qwen3-TTS",
    "commit": "022e286b",
    "files": ["finetuning/dataset.py", "finetuning/sft_12hz.py"],
}
SIDECAR_SCHEMA = "galatea.voice.style_adapter.v2"
RECEIPT_SCHEMA = "galatea.voice.g6_run_receipt.v2"
ADAPTER_WEIGHTS = "style_adapter.safetensors"
ADAPTER_SIDECAR = "style_adapter.json"
CHECKPOINT_FILE = "model.safetensors"
CHECKPOINT_FP32_FILE = "model.fp32.safetensors"  # --save_fp32_last: same keys as model.safetensors, in float32
G6_SOURCES = ("dataset.py", "sft_12hz.py", "style_adapter.py", "style_infer.py")

# Exit codes of sft_12hz.py (each also written to the run receipt as `outcome`).
EXIT_UNUSABLE_LABELS = 3
EXIT_NONFINITE_LOSS = 4
EXIT_BASE_MODEL = 5
EXIT_NOT_FP32 = 6
EXIT_ALIGNMENT_GATE = 7   # a gate report was given and does not pass (failing, unreadable or from another model)

OK = "ok"
MISSING = "missing"
MALFORMED = "malformed"
NONFINITE = "nonfinite"
OUT_OF_RANGE = "out_of_range"
STATUS_CODES: Dict[str, int] = {OK: 0, MISSING: 1, MALFORMED: 2, NONFINITE: 3, OUT_OF_RANGE: 4}
STATUS_NAMES: Dict[int, str] = {code: name for name, code in STATUS_CODES.items()}

_BOX_LO = tuple(TARGET_BOX[c][0] for c in COORDS)
_BOX_HI = tuple(TARGET_BOX[c][1] for c in COORDS)


# --------------------------------------------------------------------------- labels


def _is_real(x: Any) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def coerce_style(raw: Any) -> Tuple[Optional[Tuple[float, ...]], str, str]:
    """Structural check of one style vector.

    Accepts 4 real numbers in COORDS order (list or tuple), a 1-D tensor or array with 4 elements, or a
    dict keyed exactly by COORDS.  Returns (values, status, detail); values is set only when status is
    OK.  detail is a short tag for logs and never contains the raw content.
    """
    if raw is None:
        return None, MISSING, "null"
    if isinstance(raw, dict):
        if set(raw.keys()) != set(COORDS):
            return None, MALFORMED, "dict_keys"
        raw = [raw[c] for c in COORDS]
    elif isinstance(raw, torch.Tensor):
        if raw.dim() != 1 or raw.numel() != STYLE_DIM:
            return None, MALFORMED, "tensor_shape"
        raw = raw.detach().to("cpu", torch.float64).tolist()
    elif not isinstance(raw, (list, tuple, str, bytes)) and hasattr(raw, "ndim") and hasattr(raw, "tolist"):
        if raw.ndim != 1:
            return None, MALFORMED, "array_shape"
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        return None, MALFORMED, "type_" + type(raw).__name__
    if len(raw) != STYLE_DIM:
        return None, MALFORMED, "len_%d" % len(raw)
    if not all(_is_real(v) for v in raw):
        return None, MALFORMED, "non_numeric"
    values = tuple(float(v) for v in raw)
    if not all(math.isfinite(v) for v in values):
        return None, NONFINITE, "nan_or_inf"
    return values, OK, ""


def parse_train_style(item: Any) -> Tuple[Tuple[float, ...], str, str]:
    """Check the `style` of one training line (lock check R3.P2).

    Returns (values_used, status, detail).  A valid label (a JSON array of 4 finite numbers, each in
    [-1, 1]) is returned unchanged, never clipped.  Anything else returns the origin.
    """
    if not isinstance(item, dict) or "style" not in item:
        return ORIGIN, MISSING, "absent"
    raw = item["style"]
    if raw is not None and not isinstance(raw, list):
        return ORIGIN, MALFORMED, "type_" + type(raw).__name__
    values, status, detail = coerce_style(raw)
    if status != OK:
        return ORIGIN, status, detail
    lo, hi = TRAIN_LABEL_RANGE
    if not all(lo <= v <= hi for v in values):
        return ORIGIN, OUT_OF_RANGE, "outside_[-1,1]"
    return values, OK, ""


def parse_train_styles(
    data_list: Sequence[Any], max_logged: int = 20
) -> Tuple[List[Tuple[float, ...]], List[str]]:
    """Check every training line once.  Unusable lines get the origin and are logged (line index and
    status only, never text); the first `max_logged` individually, then one summary.  All indices go to
    the run receipt."""
    values: List[Tuple[float, ...]] = []
    statuses: List[str] = []
    n_bad = 0
    for index, item in enumerate(data_list):
        used, status, detail = parse_train_style(item)
        values.append(used)
        statuses.append(status)
        if status != OK:
            n_bad += 1
            if n_bad <= max_logged:
                LOG.warning(
                    "[G6][R3.P2] style %s (%s) at line index %d: unusable label (origin [0, 0, 0, 0] if allowed)",
                    status,
                    detail,
                    index,
                )
    if n_bad:
        LOG.warning(
            "[G6][R3.P2] %d of %d training lines have unusable style labels %s; all line indices are in the run receipt",
            n_bad,
            len(statuses),
            json.dumps(unusable_label_summary(statuses), sort_keys=True),
        )
    return values, statuses


def unusable_label_summary(statuses: Sequence[str]) -> Dict[str, int]:
    """Counts of unusable labels by status (empty when every line is usable)."""
    return {k: v for k, v in sorted(Counter(statuses).items()) if k != OK}


def clip_to_target_box(s: Any) -> Any:
    """Clip to the target box (inference only).  Takes 4 numbers or a tensor whose last dim is 4."""
    if isinstance(s, torch.Tensor):
        lo = torch.tensor(_BOX_LO, dtype=s.dtype, device=s.device)
        hi = torch.tensor(_BOX_HI, dtype=s.dtype, device=s.device)
        return torch.minimum(torch.maximum(s, lo), hi)
    if len(s) != STYLE_DIM:
        raise ValueError("style vector must have %d coordinates" % STYLE_DIM)
    return tuple(min(max(float(v), lo), hi) for v, lo, hi in zip(s, _BOX_LO, _BOX_HI))


# --------------------------------------------------------------------------- adapter


class StyleAdapter(nn.Module):
    """style(s): R^4 -> 64 -> d_model with tanh; the last layer starts at zero, so step 0 is plain SFT.

    pin_origin=True (default) computes W2 (tanh(W1 s + b1) - tanh(b1)) without an output bias, so the
    origin maps to exactly zero at every step: the origin voice stays row 3000 alone, the plain
    custom-voice inference path gives the origin, and origin fallbacks train exactly like plain SFT.
    pin_origin=False is the literal MLP with an output bias (also zero-initialised).
    The adapter always computes in its own parameter dtype (fp32), also inside a bf16 autocast region.
    """

    def __init__(self, d_model: int, in_dim: int = STYLE_DIM, hidden_dim: int = HIDDEN_DIM, pin_origin: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.pin_origin = bool(pin_origin)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.d_model, bias=not self.pin_origin)
        nn.init.zeros_(self.fc2.weight)
        if self.fc2.bias is not None:
            nn.init.zeros_(self.fc2.bias)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=s.device.type, enabled=False):
            h = torch.tanh(self.fc1(s.to(self.fc1.weight.dtype)))
            if self.pin_origin:
                h = h - torch.tanh(self.fc1.bias)
            return self.fc2(h)


def build_style_adapter(d_model: int, *, seed: int = 0, pin_origin: bool = True) -> StyleAdapter:
    """Build the adapter from its own seed without consuming the global RNG, so the data order of the
    G6 script stays identical to the official one."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return StyleAdapter(d_model, pin_origin=pin_origin)


def style_norm_penalty(
    style_embedding: torch.Tensor, speaker_embedding: torch.Tensor, ratio: float = NORM_BOUND_RATIO
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Squared hinge on ||style(s)|| above ratio * ||spk||, per sample, mean over the batch.

    Returns (penalty, over_bound, norm_ratio).  penalty is 0 unless a sample is strictly above the
    bound, and only the adapter receives its gradient (spk is detached).  over_bound is a bool tensor
    (B,); norm_ratio is ||style|| / ||spk|| (B,), detached.
    """
    style_norm = torch.linalg.vector_norm(style_embedding.float(), dim=-1)
    spk_norm = torch.linalg.vector_norm(speaker_embedding.detach().float(), dim=-1)
    excess = torch.relu(style_norm - ratio * spk_norm)
    penalty = excess.pow(2).mean()
    norm_ratio = style_norm.detach() / spk_norm.clamp_min(torch.finfo(torch.float32).tiny)
    return penalty, excess.detach() > 0, norm_ratio


# --------------------------------------------------------------------------- files and pins


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    """sha256 of a tensor's raw bytes (little-endian, any dtype incl. bf16), e.g. the saved row 3000."""
    flat = t.detach().to("cpu").clone().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def row_sha256_by_dtype(row: torch.Tensor) -> Dict[str, str]:
    """sha256 of row 3000 as it reads after loading the checkpoint in float32 or in bfloat16."""
    return {name: tensor_sha256(row.detach().to(dtype)) for name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16))}


def source_sha256(directory: Optional[str] = None) -> Dict[str, str]:
    """sha256 of the G6 source files as run (they are not committed by this code)."""
    directory = directory or os.path.dirname(os.path.abspath(__file__))
    out = {}
    for name in G6_SOURCES:
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            out[name] = sha256_file(path)
    return out


def hf_snapshot_info(path: str) -> Tuple[Optional[str], Optional[str]]:
    """(repo_id, revision) when path is a Hugging Face cache snapshot (.../models--org--name/snapshots/<rev>),
    else (None, None)."""
    parts = os.path.normpath(os.path.abspath(path)).replace("\\", "/").split("/")
    if len(parts) < 3 or parts[-2] != "snapshots":
        return None, None
    repo_id = None
    if parts[-3].startswith("models--"):
        repo_id = "/".join(parts[-3][len("models--"):].split("--", 1))
    return repo_id, parts[-1]


def _plain_file_name(name: Any) -> bool:
    return isinstance(name, str) and bool(name) and os.path.basename(name) == name and name not in (".", "..")


def save_style_adapter(
    adapter: StyleAdapter,
    out_dir: str,
    *,
    base: Optional[Dict[str, Any]] = None,
    checkpoint: Optional[Dict[str, Any]] = None,
    speaker_row: Optional[torch.Tensor] = None,
    code_commit: str = "uncommitted",
    norm_bound_ratio: float = NORM_BOUND_RATIO,
    alignment: Optional[str] = None,
    run: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write style_adapter.safetensors and its JSON sidecar into out_dir; returns the sidecar.

    alignment: the training objective's target pairing ("inference" or "official", sft_12hz.py --alignment).

    base: model_id (repo id), local_path, revision and file hashes of the base snapshot.
    checkpoint: the sha256 of the model.safetensors saved next to this adapter (and of the FP32 copy).
    speaker_row: the saved row 3000; its sha256 is recorded for float32 and bfloat16 loading.
    """
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    weights_path = os.path.join(out_dir, ADAPTER_WEIGHTS)
    state = {k: v.detach().to("cpu").contiguous() for k, v in adapter.state_dict().items()}
    save_file(state, weights_path, metadata={"schema": SIDECAR_SCHEMA})
    sidecar = {
        "schema": SIDECAR_SCHEMA,
        "weights_file": ADAPTER_WEIGHTS,
        "weights_sha256": sha256_file(weights_path),
        "weights_dtype": str(adapter.fc1.weight.dtype).replace("torch.", ""),
        "in_dim": adapter.in_dim,
        "hidden_dim": adapter.hidden_dim,
        "out_dim": adapter.d_model,
        "activation": "tanh",
        "last_layer_zero_init": True,
        "pin_origin": adapter.pin_origin,
        "coords": list(COORDS),
        "target_box": {c: list(TARGET_BOX[c]) for c in COORDS},
        "target_box_applied": "inference_only",
        "train_label_range": list(TRAIN_LABEL_RANGE),
        "norm_bound_ratio": float(norm_bound_ratio),
        "alignment": alignment,
        "speaker_row": {
            "index": SPEAKER_ROW,
            "slot": SPEAKER_SLOT,
            "saved_dtype": None if speaker_row is None else str(speaker_row.dtype).replace("torch.", ""),
            "sha256": {} if speaker_row is None else row_sha256_by_dtype(speaker_row),
        },
        "checkpoint": dict(checkpoint or {}),
        "base": dict(base or {"model_id": BASE_MODEL, "local_path": None, "revision": BASE_REVISION}),
        "official_code": OFFICIAL_CODE,
        "g6_code_commit": code_commit,
        "g6_source_sha256": source_sha256(),
        "run": dict(run or {}),
    }
    with open(os.path.join(out_dir, ADAPTER_SIDECAR), "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return sidecar


def load_style_adapter(path: str, map_location: Any = "cpu") -> Tuple[StyleAdapter, Dict[str, Any]]:
    """Load an adapter from its directory (or sidecar path).  Refuses a sidecar whose coordinate order or
    target box differs from this code, or whose weights file does not match the recorded sha256.
    Use verify_checkpoint() to check the model weights it was saved with."""
    from safetensors.torch import load_file

    sidecar_path = path if str(path).endswith(".json") else os.path.join(path, ADAPTER_SIDECAR)
    with open(sidecar_path, "r", encoding="utf-8") as f:
        sidecar = json.load(f)
    if sidecar.get("schema") != SIDECAR_SCHEMA:
        raise ValueError("unknown style adapter schema %r" % (sidecar.get("schema"),))
    if tuple(sidecar.get("coords") or ()) != COORDS:
        raise ValueError("style adapter coordinate order %r != %r" % (sidecar.get("coords"), list(COORDS)))
    box = {c: tuple(v) for c, v in (sidecar.get("target_box") or {}).items()}
    if box != TARGET_BOX:
        raise ValueError("style adapter target box %r != %r" % (sidecar.get("target_box"), TARGET_BOX))
    if int(sidecar.get("in_dim", -1)) != STYLE_DIM:
        raise ValueError("style adapter in_dim %r != %d" % (sidecar.get("in_dim"), STYLE_DIM))
    name = sidecar.get("weights_file")
    if not _plain_file_name(name):
        raise ValueError("invalid weights_file %r" % (name,))
    weights_path = os.path.join(os.path.dirname(os.path.abspath(sidecar_path)), name)
    digest = sha256_file(weights_path)
    if digest != sidecar.get("weights_sha256"):
        raise ValueError("style adapter weights sha256 %s != sidecar %s" % (digest, sidecar.get("weights_sha256")))
    adapter = StyleAdapter(
        int(sidecar["out_dim"]),
        in_dim=int(sidecar["in_dim"]),
        hidden_dim=int(sidecar["hidden_dim"]),
        pin_origin=bool(sidecar["pin_origin"]),
    )
    adapter.load_state_dict(load_file(weights_path), strict=True)
    adapter.to(map_location)
    adapter.eval()
    return adapter, sidecar


def verify_checkpoint(checkpoint_dir: str, sidecar: Dict[str, Any], *, include_fp32: bool = False) -> List[str]:
    """Raise ValueError unless checkpoint_dir holds the model weights this adapter was saved with (sha256
    recorded in the sidecar).  include_fp32 also checks the FP32 copy when one was saved.  Returns the
    verified file names."""
    ck = sidecar.get("checkpoint") or {}
    pairs = [(ck.get("model_file"), ck.get("model_sha256"))]
    if include_fp32 and ck.get("model_fp32_file"):
        pairs.append((ck.get("model_fp32_file"), ck.get("model_fp32_sha256")))
    verified = []
    for name, expected in pairs:
        if not _plain_file_name(name) or not expected:
            raise ValueError("sidecar does not bind a checkpoint file (%r, sha256 %r)" % (name, expected))
        actual = sha256_file(os.path.join(checkpoint_dir, name))
        if actual != expected:
            raise ValueError("%s sha256 %s != sidecar %s: wrong checkpoint for this adapter" % (name, actual, expected))
        verified.append(name)
    return verified


def read_alignment_gate(path: Optional[str], init_model_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """What the run receipt records about a check_alignment_pretrained.py report (None when no path is given):
    path, sha256, verdict, exit code, thresholds, the summary numbers and whether it ran on --init_model_path."""
    if not path:
        return None
    info: Dict[str, Any] = {"path": os.path.abspath(path)}
    try:
        info["sha256"] = sha256_file(path)
        with open(path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, ValueError) as exc:
        info["error"] = "%s: %s" % (type(exc).__name__, exc)
        return info
    summary = report.get("summary") or {}
    info.update(
        verdict=report.get("verdict"),
        exit_code=report.get("exit_code"),
        thresholds=report.get("thresholds"),
        n_utterances=summary.get("n_utterances"),
        summary={
            name: {k: (summary.get(name) or {}).get(k) for k in ("g0_ce", "g0_top1", "sub_ce", "sub_top1")}
            for name in ("official", "inference")
        },
        model_path=report.get("model_path"),
    )
    if init_model_path is not None:
        info["model_path_matches"] = report.get("model_path") == os.path.abspath(init_model_path)
    return info


def alignment_gate_warning(alignment: str, gate_info: Optional[Dict[str, Any]]) -> Optional[str]:
    """The warning sft_12hz.py logs (and records) for an inference-alignment run without a passing gate."""
    if alignment != "inference":
        return None
    if gate_info is None:
        return ("no --alignment_gate_json: the inference alignment was not checked against the pretrained base in "
                "this environment; run check_alignment_pretrained.py first")
    if gate_info.get("error"):
        return "the alignment gate report could not be read (%s)" % gate_info["error"]
    if gate_info.get("verdict") != "pass":
        return "the alignment gate verdict is %r, not 'pass'" % (gate_info.get("verdict"),)
    if gate_info.get("model_path_matches") is False:
        return "the alignment gate ran on %s, not on --init_model_path" % (gate_info.get("model_path"),)
    return None


# --------------------------------------------------------------------------- run receipt


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


class StyleRunReceipt:
    """Run receipt: outcome and exit code, unusable labels (R3.P2), norm-bound statistics, base and
    checkpoint hashes, pins.  sft_12hz.py writes it before epoch 0, at every epoch end and on exit."""

    def __init__(
        self,
        line_statuses: Sequence[str],
        *,
        norm_bound_ratio: float = NORM_BOUND_RATIO,
        penalty_coef: float = 1.0,
        style_entry: str = "adapter",
        alignment: Optional[str] = None,
        run: Optional[Dict[str, Any]] = None,
    ):
        self.line_statuses = list(line_statuses)
        self.norm_bound_ratio = float(norm_bound_ratio)
        self.penalty_coef = float(penalty_coef)
        self.style_entry = style_entry
        self.alignment = alignment
        self.run = dict(run or {})
        self.base: Dict[str, Any] = {}
        self.outcome = "running"
        self.exit_code: Optional[int] = None
        self.message: Optional[str] = None
        self.failure: Optional[Dict[str, Any]] = None
        self.speaker_embedding_norm: Optional[float] = None
        self.epochs: List[Dict[str, Any]] = []
        self.checkpoints: List[Dict[str, Any]] = []

    def start_epoch(self, epoch: int) -> None:
        self.epochs.append(
            {
                "epoch": int(epoch),
                "batches": 0,
                "samples_by_status": {s: 0 for s in STATUS_CODES},
                "norm_samples": 0,
                "norm_over_bound_samples": 0,
                "penalty_sum": 0.0,
                "penalty_max": 0.0,
                "norm_ratio_max": 0.0,
            }
        )

    def record_batch(
        self,
        status_codes: torch.Tensor,
        over_bound: Optional[torch.Tensor] = None,
        norm_ratio: Optional[torch.Tensor] = None,
        penalty: Optional[torch.Tensor] = None,
        speaker_embedding: Optional[torch.Tensor] = None,
    ) -> None:
        e = self.epochs[-1]
        e["batches"] += 1
        for code in status_codes.reshape(-1).tolist():
            e["samples_by_status"][STATUS_NAMES[int(code)]] += 1
        if over_bound is not None:
            e["norm_samples"] += int(over_bound.numel())
            e["norm_over_bound_samples"] += int(over_bound.sum().item())
        if penalty is not None:
            value = float(penalty.detach().item())
            e["penalty_sum"] += value
            e["penalty_max"] = max(e["penalty_max"], value)
        if norm_ratio is not None and norm_ratio.numel():
            e["norm_ratio_max"] = max(e["norm_ratio_max"], float(norm_ratio.max().item()))
        if self.speaker_embedding_norm is None and speaker_embedding is not None:
            self.speaker_embedding_norm = float(torch.linalg.vector_norm(speaker_embedding[0].detach().float()).item())

    @staticmethod
    def _summary(e: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(e)
        out["samples_by_status"] = dict(e["samples_by_status"])
        out["origin_fallback_samples"] = sum(v for k, v in e["samples_by_status"].items() if k != OK)
        out["norm_over_bound_frac"] = e["norm_over_bound_samples"] / e["norm_samples"] if e["norm_samples"] else 0.0
        out["penalty_mean"] = e["penalty_sum"] / e["batches"] if e["batches"] else 0.0
        return out

    def progress_line(self) -> str:
        if not self.epochs:
            return "[G6] no batches yet"
        s = self._summary(self.epochs[-1])
        if self.style_entry != "adapter":
            return "[G6] Epoch %d | style entry disabled (--no_style_adapter)" % s["epoch"]
        return (
            "[G6] Epoch %d | style penalty mean %.4g max %.4g | over norm bound %d/%d (%.3f) | "
            "max ||style||/||spk|| %.4f | origin-fallback samples %d"
            % (
                s["epoch"],
                s["penalty_mean"],
                s["penalty_max"],
                s["norm_over_bound_samples"],
                s["norm_samples"],
                s["norm_over_bound_frac"],
                s["norm_ratio_max"],
                s["origin_fallback_samples"],
            )
        )

    def add_checkpoint(self, record: Dict[str, Any]) -> None:
        self.checkpoints.append(dict(record))

    def to_dict(self) -> Dict[str, Any]:
        counts = Counter(self.line_statuses)
        return {
            "schema": RECEIPT_SCHEMA,
            "outcome": self.outcome,
            "exit_code": self.exit_code,
            "message": self.message,
            "failure": self.failure,
            "style_entry": self.style_entry,
            "alignment": self.alignment,
            "coords": list(COORDS),
            "train_label_range": list(TRAIN_LABEL_RANGE),
            "target_box": {c: list(TARGET_BOX[c]) for c in COORDS},
            "target_box_applied": "inference_only",
            "lines_total": len(self.line_statuses),
            "lines_by_status": {s: counts.get(s, 0) for s in STATUS_CODES},
            "unusable_line_index": {
                s: [i for i, st in enumerate(self.line_statuses) if st == s] for s in STATUS_CODES if s != OK
            },
            "norm_bound_ratio": self.norm_bound_ratio,
            "style_penalty_coef": self.penalty_coef,
            "speaker_embedding_norm": self.speaker_embedding_norm,
            "base": dict(self.base),
            "epochs": [self._summary(e) for e in self.epochs],
            "checkpoints": list(self.checkpoints),
            "run": self.run,
        }

    def write(self, path: str) -> None:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)

    def abort(self, path: str, outcome: str, exit_code: int, message: str, **failure: Any) -> NoReturn:
        """Write the receipt with the outcome, log the message and exit with a non-zero code."""
        self.outcome = outcome
        self.exit_code = int(exit_code)
        self.message = message
        self.failure = {k: _jsonable(v) for k, v in failure.items()} or None
        self.write(path)
        LOG.error("[G6] %s (exit %d; receipt %s)", message, self.exit_code, path)
        raise SystemExit(self.exit_code)

    def complete(self, path: str) -> None:
        self.outcome = "completed"
        self.exit_code = 0
        self.write(path)

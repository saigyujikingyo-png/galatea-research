"""Fit and reuse retrieval keys for the pinned synthetic last-hidden-state study."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


BANK_SHA256 = "41ffac1e52470004c5bce3944af48a216f5bf71137671a170962d7afd12089c4"
FORMAT = "galatea-synthetic-fisher-memory-key-v1"
TRAIN_SURFACES = (0, 1, 2, 5)
TRAIN_IDS = tuple(8 * family + surface for family in range(6) for surface in TRAIN_SURFACES)
WIDTH = 4096
SHUFFLE_SEED = 20261121


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_rows(bank):
    from samples import episodes

    if digest(bank) != BANK_SHA256:
        raise ValueError("unexpected hidden-state source")
    rows = episodes()
    with np.load(bank, allow_pickle=False) as data:
        hidden = data["hidden"]
        if (hidden.shape != (80, WIDTH) or hidden.dtype != np.float32 or not np.isfinite(hidden).all()
                or data["family"].tolist() != [r["family"] for r in rows]
                or data["split"].tolist() != [r["split"] for r in rows]
                or not np.array_equal(data["target"], np.asarray([r["target"] for r in rows], np.float32))):
            raise ValueError("hidden-state rows do not match the synthetic source")
    return rows, hidden


def extract_fit_input(bank, output):
    rows, hidden = frozen_rows(bank)
    if any(rows[i]["split"] != "train" for i in TRAIN_IDS):
        raise ValueError("held-out object in training view")
    with output.open("xb") as stream:
        np.savez_compressed(stream, hidden=hidden[list(TRAIN_IDS)], indices=TRAIN_IDS, bank_sha256=BANK_SHA256)


def fit_on_edge(training, output):
    import json
    import platform
    import socket
    import torch

    if not torch.cuda.is_available() or "RTX PRO 4000" not in torch.cuda.get_device_name(0):
        raise ValueError("this fit requires the admitted edge RTX PRO 4000")
    with np.load(training, allow_pickle=False) as data:
        source = data["hidden"]
        if (data["bank_sha256"].item() != BANK_SHA256 or tuple(data["indices"]) != TRAIN_IDS
                or source.shape != (len(TRAIN_IDS), WIDTH) or source.dtype != np.float32
                or not np.isfinite(source).all()):
            raise ValueError("training view mismatch")
        x = torch.as_tensor(source, device="cuda:0", dtype=torch.float64)
    lengths = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    if torch.any(lengths < 1e-12):
        raise ValueError("missing training state")
    x = x / lengths
    mean = x.mean(dim=0)
    labels = np.repeat(np.arange(6), len(TRAIN_SURFACES))
    shuffled = labels.reshape(6, -1).copy()
    rng = np.random.default_rng(SHUFFLE_SEED)
    for col in range(len(TRAIN_SURFACES)):
        shuffled[:, col] = rng.permutation(shuffled[:, col])

    def fit(label):
        y = torch.as_tensor(label, device=x.device, dtype=torch.long)
        centers = torch.stack([x[y == group].mean(dim=0) for group in range(6)])
        residual = x - centers[y]
        gram = residual @ residual.T
        ridge = torch.clamp(0.1 * gram.diagonal().mean(), min=1e-12)
        centered = centers - mean
        # Woodbury gives ridge * inv(R.T @ R + ridge I), without a 4096 x 4096 matrix.
        dual = torch.linalg.solve(gram + ridge * torch.eye(len(x), device=x.device, dtype=x.dtype),
                                  residual @ centered.T)
        discriminants = centered - dual.T @ residual
        # Left eigensystem gives the thin SVD. Centered centroids span at most five axes.
        eigenvalues, left = torch.linalg.eigh(discriminants @ discriminants.T)
        eigenvalues = eigenvalues.flip(0)[:5]
        left = left.flip(1)[:, :5]
        keep = eigenvalues > max(1e-24, eigenvalues[0].item() * 1e-16)
        if not keep.any():
            raise ValueError("empty discriminant subspace")
        basis = (left[:, keep].T @ discriminants) / torch.sqrt(eigenvalues[keep]).unsqueeze(1)
        return basis.cpu().numpy(), ridge.item()

    fitted, ridge = fit(labels)
    control, control_ridge = fit(shuffled.reshape(-1))
    with output.open("xb") as stream:
        np.savez_compressed(stream, format=FORMAT, bank_sha256=BANK_SHA256, train_ids=TRAIN_IDS,
                            fit_sha256=digest(training), mean=mean.cpu().numpy(), projected=fitted,
                            shuffled=control, ridge=ridge, shuffled_ridge=control_ridge)
    print(json.dumps({"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "cuda": torch.version.cuda, "numpy": np.__version__, "python": platform.python_version(),
                      "train_rows": len(x), "width": WIDTH, "fitted_dimensions": len(fitted),
                      "shuffled_dimensions": len(control), "ridge": ridge, "shuffled_ridge": control_ridge,
                      "fit_sha256": digest(training), "artifact_sha256": digest(output)}), flush=True)


def load_projection(path, arm="projected"):
    if arm not in ("projected", "shuffled"):
        raise ValueError("unknown projection")
    with np.load(path, allow_pickle=False) as data:
        if (data["format"].item() != FORMAT or data["bank_sha256"].item() != BANK_SHA256
                or tuple(data["train_ids"]) != TRAIN_IDS):
            raise ValueError("incompatible memory projection")
        mean, basis = data["mean"], data[arm]
    if (mean.shape != (WIDTH,) or basis.ndim != 2 or basis.shape[1] != WIDTH or not 1 <= len(basis) <= 5
            or not np.isfinite(mean).all() or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(len(basis)), rtol=0., atol=1e-6)):
        raise ValueError("invalid projection parameters")
    return mean, basis


def memory_key(state, projection=None):
    """Return an association key or None when the input carries no usable direction."""
    if state is None:
        return None
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (WIDTH,) or not np.isfinite(state).all():
        raise ValueError("invalid hidden state")
    norm = np.linalg.norm(state)
    if norm < 1e-12:
        return None
    unit = state / norm
    if projection is None:
        return unit
    mean, basis = projection
    key = basis @ (unit - mean)
    length = np.linalg.norm(key)
    return None if length < 1e-12 else key / length


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("extract", "fit"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "extract":
        extract_fit_input(args.source, args.output)
    else:
        fit_on_edge(args.source, args.output)
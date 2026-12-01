"""Fit a bounded MinMax and L2 selector using the pinned Canonical MELD Train cache."""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import time

import numpy as np
import scipy
from scipy.optimize import minimize
import sklearn
from sklearn.preprocessing import MinMaxScaler

from audio.pipeline import CANONICAL, CANONICAL_HASH, load_cache, sha256, write_json, write_npz


BASE_COMMIT = "0914ed3e456a72c30682479d62cba9ed20a28b4a"
ROLE_HASHES = {
    "train": "198c3c3deef3350d0daa23ec0b536de087b2d498849a6d3528e379a84ee1ae0d",
    "validation": "cea0761357d0cad5c34bfe2d2930b4befcff4df29738bfcb5505675cd9b66163",
}
MANIFEST_SHA256 = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
FIELDS_SHA256 = "a34ab231ba418263fe385d9cf18aa2d5ef2227a4a55a3e8e761debe319a9c3bb"
COST = 0.01


def verified_cache(path, role):
    if sha256(CANONICAL) != CANONICAL_HASH or sha256(path) != ROLE_HASHES[role]:
        raise ValueError(f"{role}: unexpected canonical input digest")
    arrays, meta = load_cache(path, role)
    if (
        meta["dataset"] != "MELD" or meta["profile"] != "compare" or meta["smoke"]
        or meta["manifest_sha256"] != MANIFEST_SHA256 or meta["feature_fields_sha256"] != FIELDS_SHA256
        or arrays["features"].shape != ({"train": 9989, "validation": 1109}[role], 6373)
        or not np.isfinite(arrays["features"]).all()
        or np.any((arrays["label"] < 0) | (arrays["label"] > 6))
        or np.count_nonzero(~arrays["valid"]) != 1
    ):
        raise ValueError(f"{role}: invalid aligned ComParE input")
    return arrays, meta


def fit(path, output):
    started = time.monotonic()
    cache, meta = verified_cache(path, "train")
    rows = cache["valid"]
    labels = cache["label"][rows]
    if len(np.unique(labels)) != 7:
        raise ValueError("MELD Train lacks one or more classes")
    scaler = MinMaxScaler(clip=False).fit(cache["features"][rows].astype(np.float64))
    inputs = np.empty((len(labels), 6374), dtype=np.float64)
    inputs[:, :-1] = scaler.transform(cache["features"][rows].astype(np.float64))
    inputs[:, -1] = 1
    targets = 2.0 * (labels[:, None] == np.arange(7)[None, :]) - 1
    shape = (inputs.shape[1], targets.shape[1])
    evaluations = 0

    def primal(params):
        nonlocal evaluations
        theta = params.reshape(shape)
        margin = 1 - targets * (inputs @ theta)
        np.maximum(margin, 0, out=margin)
        value = 0.5 * np.vdot(theta, theta) + COST * np.vdot(margin, margin)
        gradient = theta - (2 * COST) * (inputs.T @ (targets * margin))
        evaluations += 1
        if evaluations % 100 == 0:
            print(f"iteration call {evaluations}, objective {value:.9f}", flush=True)
        return value, gradient.ravel()

    result = minimize(
        primal, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
        options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 5000, "maxcor": 20},
    )
    max_gradient = float(np.abs(result.jac).max())
    if not result.success or not np.isfinite(result.fun) or max_gradient > 1e-3:
        raise ValueError(f"unconverged L2 selector: {result.message}, gradient {max_gradient}")
    strength = np.linalg.norm(result.x.reshape(shape)[:-1], axis=1)
    ranked = np.lexsort((np.arange(len(strength)), -strength))
    coordinates = np.sort(ranked[:1611])
    write_npz(
        output, coordinates=coordinates, data_min=scaler.data_min_[coordinates],
        select_multiplier=scaler.scale_[coordinates], select_offset=scaler.min_[coordinates],
    )
    receipt = {
        "kind": "v2_train_only_minmax_l2_selector", "role": "train", "fit_rows": int(rows.sum()),
        "base_commit": BASE_COMMIT, "canonical_sha256": CANONICAL_HASH,
        "train_cache_sha256": meta["cache_sha256"], "feature_fields_sha256": meta["feature_fields_sha256"],
        "selector_sha256": sha256(output), "code_sha256": sha256(__file__),
        "multiclass": "seven one-vs-rest", "objective": "L2 squared hinge with penalized unit intercept",
        "C": COST, "minmax_clip": False, "success": bool(result.success),
        "iterations": result.nit, "evaluations": result.nfev, "objective_value": float(result.fun),
        "max_abs_gradient": max_gradient, "termination": result.message,
        "hostname": socket.gethostname(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "wall_seconds": time.monotonic() - started,
    }
    write_json(output.with_suffix(".json"), receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit(args.train, args.output)

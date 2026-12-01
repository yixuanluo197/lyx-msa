"""Optimize the MELD Train-only L2 squared-hinge OVR objective with dense BLAS."""

from pathlib import Path
import socket
import time

import numpy as np
import scipy
from scipy.optimize import minimize
import sklearn
from sklearn.preprocessing import StandardScaler

from audio.pipeline import CANONICAL_HASH, load_cache, sha256, write_json, write_npz

start = time.monotonic()
cache, meta = load_cache(Path("formal/train_6373_aligned.npz"), "train")
assert not meta["smoke"] and meta["dataset"] == "MELD" and meta["profile"] == "compare"
supervised = cache["valid"] & (cache["label"] >= 0)
assert int(supervised.sum()) == 9988 and len(np.unique(cache["label"][supervised])) == 7
scaler = StandardScaler().fit(cache["features"][cache["valid"]])
normalized = scaler.transform(cache["features"][supervised])
x = np.empty((len(normalized), normalized.shape[1] + 1), dtype=np.float64)
x[:, :-1] = normalized
x[:, -1] = 1.0
y = 2.0 * (cache["label"][supervised, None] == np.arange(7)[None, :]) - 1.0
del normalized, cache
shape = (x.shape[1], y.shape[1])
evaluations = 0
C = 0.01

def primal(params):
    global evaluations
    theta = params.reshape(shape)
    margin = x @ theta
    margin *= -y
    margin += 1.0
    np.maximum(margin, 0.0, out=margin)
    cost = 0.5 * np.vdot(theta, theta) + C * np.vdot(margin, margin)
    gradient = theta - (2.0 * C) * (x.T @ (y * margin))
    evaluations += 1
    if evaluations % 100 == 0:
        print({"evaluations": evaluations, "objective": float(cost), "max_grad": float(np.abs(gradient).max()),
               "seconds": time.monotonic() - start}, flush=True)
    return cost, gradient.ravel()

print(f"vectorized L2-SVM with input {x.shape} and OVR target {y.shape}", flush=True)
result = minimize(primal, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                  options={"gtol": 1e-7, "ftol": 1e-13, "maxiter": 5000, "maxcor": 20})
gradient_max = float(np.abs(result.jac).max())
if not result.success or not np.isfinite(result.fun) or gradient_max > 1e-3:
    raise ValueError(f"unsatisfactory dense primal optimization: {result.message}, max_grad {gradient_max}")
coefficients = result.x.reshape(shape)[:-1]
strength = np.linalg.norm(coefficients, axis=1)
coordinates = np.sort(np.lexsort((np.arange(len(strength)), -strength))[:1611])
output = Path("formal/primal_vectorized_standby/selector_1611.npz")
write_npz(output, coordinates=coordinates,
          train_mean=scaler.mean_[coordinates].astype(np.float32),
          train_scale=scaler.scale_[coordinates].astype(np.float32))
receipt = {
    "kind": "vectorized_same_objective_train_only_selector_standby",
    "role": "train",
    "n_train_fit": int(supervised.sum()),
    "canonical_sha256": CANONICAL_HASH,
    "train_cache_sha256": meta["cache_sha256"],
    "feature_fields_sha256": meta["feature_fields_sha256"],
    "selector_sha256": sha256(output),
    "success": bool(result.success),
    "iterations": int(result.nit),
    "evaluations": int(result.nfev),
    "objective": float(result.fun),
    "max_abs_gradient": gradient_max,
    "termination": str(result.message),
    "solver": "SciPy L-BFGS-B, same seven primal LinearSVC C=.01 L2 squared-hinge objectives with penalized bias",
    "scikit_learn": sklearn.__version__,
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "hostname": socket.gethostname(),
    "seconds": time.monotonic() - start,
    "script_sha256": sha256(Path(__file__)),
}
write_json(output.with_suffix(".json"), receipt)
print(receipt, flush=True)

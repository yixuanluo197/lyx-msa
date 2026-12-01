"""Create an independent V2 copy of each frozen COSMIC-style bundle and replay bounded examples."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from normalization import FourLayerFusion


REPO = Path(__file__).resolve().parents[2]
V1 = REPO / "features_reconstructed"
CODE = REPO / "extractor_reconstruction/text/run.py"
V2 = REPO / "features_reconstructed_v2/text"
CANONICAL = REPO / "canonical_split/canonical_split_manifest.json"
BASE_COMMIT = "4dbf8c628a22adb43d68573887f25c49f354cfba"
CMERC = "815c7c060914f5b55db816c0ba3662b11d08552f"
RAW_SAMPLE = "132de4c5cbca15e36243326e2cf117b0d6cebc52334dd91cd1b2267f48312453"
DATASETS = ("IEMOCAP", "MELD")
ROLES = ("train", "validation")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trusted_copy(source, destination, expected):
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = destination.with_suffix(destination.suffix + ".part")
        try:
            with source.open("rb") as reader, stage.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
            if sha256(stage) != expected:
                raise ValueError(f"Source hash mismatch: {source.name}")
            stage.rename(destination)
        finally:
            stage.unlink(missing_ok=True)
    if sha256(destination) != expected:
        raise ValueError(f"Independent V2 copy changed: {destination.name}")


def prepare_bundle(dataset, release):
    source = V1 / "assets/text/frozen" / dataset
    bundle = V2 / "weights" / dataset
    origin_receipt = release["training_receipts"]["text"][dataset]
    name = "checkpoint_receipt.json"
    trusted_copy(source / name, bundle / name, origin_receipt["inference_bundle_receipt_sha256"])
    receipt = json.loads((bundle / name).read_bytes())
    if receipt["smoke"] or receipt["sha256"] != origin_receipt["inference_bundle_model_sha256"]:
        raise ValueError(f"{dataset}: expected formal frozen V1 weights")
    for name, digest in receipt["bundled_file_sha256"].items():
        trusted_copy(source / name, bundle / name, digest)
    return bundle, receipt["sha256"]


def upstream_prefix(source):
    """Compile the normalization statements directly from the pinned official forward."""
    tree = ast.parse(source)
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Model")
    forward = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    begin = next(index for index, line in enumerate(forward.body)
                 if isinstance(line, ast.Assign) and ast.unparse(line.targets[0]) == "[r1, r2, r3, r4]")
    stop = next(index for index, line in enumerate(forward.body[begin:], begin)
                if isinstance(line, ast.Assign) and ast.unparse(line.targets[0]) == "U")
    return compile(ast.Module(body=forward.body[begin:stop + 1], type_ignores=[]), CMERC, "exec")


def check_fusion(layers, reference):
    # One real thread of BOS vectors and one shorter slice padded to the same length.
    batch = [torch.stack((layer, nn.functional.pad(layer[:-3], (0, 0, 0, 3))), dim=1) for layer in layers]
    checks = {}
    with torch.no_grad():
        for strategy in ("LN", "BN", "LN2", "none"):
            model = FourLayerFusion(strategy).eval()
            args = {"norm_strategy": strategy}
            if strategy in {"LN", "BN"}:
                for i, suffix in enumerate("abcd"):
                    norm = model.norms[i]
                    norm.weight.fill_(1 + i * .1)
                    norm.bias.fill_(i * .05)
                    if strategy == "BN":
                        norm.running_mean.fill_(i * .2)
                        norm.running_var.fill_(1 + i * .3)
                    args[f"norm{strategy}{suffix}"] = norm
            context = {"self": SimpleNamespace(**args), "U": batch, "nn": nn}
            exec(reference, context)
            got = model(batch)
            if not torch.equal(got, context["U"]) or not torch.isfinite(got).all():
                raise ValueError(f"Text normalization differs from official {strategy} path")
            checks[strategy] = {"bitwise_equal_to_official_prefix": True, "shape": list(got.shape)}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(4)
    base_release = subprocess.check_output(
        ["git", "show", f"{BASE_COMMIT}:extractor_reconstruction/FEATURE_MANIFEST.json"], cwd=REPO)
    release = json.loads(base_release)
    source = subprocess.check_output(["git", "show", f"{CMERC}:model_cm.py"], cwd=REPO)
    reference = upstream_prefix(source.decode("utf-8"))
    if CODE.read_bytes() != subprocess.check_output(
            ["git", "show", f"{BASE_COMMIT}:extractor_reconstruction/text/run.py"], cwd=REPO):
        raise ValueError("Inherited extractor differs from the verified V1 release")
    sample = V2 / "inputs/clean_smoke_input_manifest.jsonl"
    trusted_copy(V1 / "clean_smoke_input_manifest.jsonl", sample, RAW_SAMPLE)
    for line in sample.read_bytes().splitlines():
        if json.loads(line)["split"] not in ROLES:
            raise ValueError("Unexpected input outside Train/Validation")

    summary = {"stage": "bounded_engineering_smoke", "v1_commit": BASE_COMMIT,
               "official_cmerc_commit": CMERC, "official_model_sha256": hashlib.sha256(source).hexdigest(),
               "extractor_sha256": sha256(CODE), "sample_sha256": RAW_SAMPLE, "runs": {}}
    for dataset in DATASETS:
        bundle, checkpoint_sha = prepare_bundle(dataset, release)
        for role in ROLES:
            output = V2 / "features" / dataset / f"{role}.npz"
            if not output.exists():
                subprocess.run([sys.executable, "-B", str(CODE), "--dataset", dataset, "--assets", str(bundle),
                                "extract", "--manifest", str(sample), "--canonical", str(CANONICAL), "--split", role,
                                "--checkpoint", str(bundle / "model.pt"), "--data-bin", str(bundle / "data-bin"),
                                "--limit", "8", "--repeat", "--output", str(output)], check=True)
            proof = json.loads(output.with_suffix(".receipt.json").read_bytes())
            if (not proof["repeated_array_equal"] or proof["source_manifest_sha256"] != RAW_SAMPLE
                    or proof["checkpoint_sha256"] != checkpoint_sha or proof["feature_sha256"] != sha256(output)):
                raise ValueError("Unexpected V2 text smoke receipt")
            v1 = V1 / "assets/text/final_smoke" / dataset / "text" / f"smoke_{role}.npz"
            with np.load(output, allow_pickle=False) as result, np.load(v1, allow_pickle=False) as original:
                identity_equal = all(np.array_equal(result[name], original[name][:8])
                                     for name in ("dialogue_id", "utterance_id", "utterance_index"))
                features = result["features"]
                if not identity_equal or features.shape != (8, 4, 1024) or features.dtype != np.float32:
                    raise ValueError("V2 and V1 smoke identity or output layout differs")
                delta = float(np.max(np.abs(features - original["features"][:8])))
                if not np.allclose(features, original["features"][:8], rtol=1e-4, atol=1e-4):
                    raise ValueError("V2 replay differs from V1 frozen text beyond float32 tolerance")
            layers = [torch.from_numpy(features[:, i, :]) for i in range(4)]
            summary["runs"][f"{dataset}/{role}"] = {
                "shape": list(features.shape), "dtype": str(features.dtype), "checkpoint_sha256": checkpoint_sha,
                "extractor_output_sha256": proof["feature_sha256"], "repeat_bitwise_equal": True,
                "match_v1_id_order": identity_equal, "max_absolute_error_vs_v1": delta,
                "downstream_check": check_fusion(layers, reference),
            }
    result_path = V2 / "smoke_receipt.json"
    result_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(result_path, sha256(result_path))


if __name__ == "__main__":
    main()

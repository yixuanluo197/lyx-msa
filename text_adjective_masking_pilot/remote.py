"""Run the pilot worker in the original Fairseq environment with private scratch inputs."""
import argparse
import re
import shlex
import subprocess
from pathlib import Path

from paired_inference.text import STAGE_MANIFEST, STAGE_MANIFEST_SHA256, verify


ROOT = Path(__file__).resolve().parent


def submit(args):
    verify(STAGE_MANIFEST, STAGE_MANIFEST_SHA256)
    if (not re.fullmatch(r"[A-Za-z0-9_.@-]+", args.host) or args.host.startswith("-")
            or args.output.exists() or args.output.with_suffix(".worker.log").exists()):
        raise ValueError("Use a configured host and fresh private output")
    if args.phase == "extract" and (args.gpu is None or args.gpu == 4 or not args.gpu_uuid):
        raise ValueError("An explicitly verified healthy physical GPU is required")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.host]
    remote = subprocess.check_output([*ssh, "umask 077 && mktemp -d"], text=True).strip()
    if not re.fullmatch(r"/tmp/[A-Za-z0-9_.-]+", remote):
        raise ValueError("Remote host did not allocate a private scratch directory")

    def put(source, name):
        with source.open("rb") as stream:
            subprocess.run([*ssh, "umask 077 && cat > " + shlex.quote(f"{remote}/{name}")], stdin=stream, check=True)

    def get(name, dest):
        with dest.open("xb") as handle:
            subprocess.run([*ssh, "cat " + shlex.quote(f"{remote}/{name}")], stdout=handle, check=True)

    for path in (args.request, args.output):
        if ROOT / "local" not in path.resolve().parents:
            raise ValueError("Pilot worker request and output belong in ignored local storage")
    extension = "json" if args.phase == "plan" else "npz"
    remote_out = f"result.{extension}"
    command = [args.python, "-B", f"{remote}/fairseq_worker.py", args.phase, "--dataset", args.dataset,
               "--stage", args.stage, "--manifest", f"{remote}/upstream.json",
               "--request", f"{remote}/request.json", "--output", f"{remote}/{remote_out}"]
    if args.phase == "extract":
        command.extend(("--gpu-uuid", args.gpu_uuid))
    environment = ["env", f"PYTHONPATH={args.pythonpath}", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                   f"CUDA_VISIBLE_DEVICES={args.gpu if args.phase == 'extract' else '-1'}", "OMP_NUM_THREADS=2",
                   "OPENBLAS_NUM_THREADS=1", "CUBLAS_WORKSPACE_CONFIG=:4096:8"]
    try:
        put(ROOT / "fairseq_worker.py", "fairseq_worker.py")
        put(ROOT / "masking.py", "masking.py")
        put(ROOT.parent / "paired_inference/text.py", "text.py")
        put(STAGE_MANIFEST, "upstream.json")
        put(args.request, "request.json")
        with args.output.with_suffix(".worker.log").open("xb") as log:
            subprocess.run([*ssh, "umask 077 && " + shlex.join([*environment, *command])],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        get(remote_out, args.output)
        if args.phase == "extract":
            get("result.json", args.output.with_suffix(".json"))
    finally:
        subprocess.run([*ssh, "rm -rf -- " + shlex.quote(remote)], check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["plan", "extract"])
    parser.add_argument("--dataset", required=True, choices=["IEMOCAP", "MELD"])
    for field in ("python", "pythonpath", "host", "stage"):
        parser.add_argument(f"--{field}", required=True)
    for field in ("request", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gpu-uuid")
    submit(parser.parse_args())


if __name__ == "__main__":
    main()

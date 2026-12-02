"""Schedule a prepared experiment stage with supervised tmux jobs."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path.home() / "lyx_iemocap_face_crop_20261202"
LAUNCHER = Path(__file__).with_name("launch_biggpu.sh")
AVAILABLE = (1, 2, 3, 7)


def gpu_for(root, name):
    path = root/"logs"/(name+".command")
    if not path.is_file():
        raise ValueError(f"Missing launch receipt for {name}")
    return int(re.fullmatch(r"host GPU (\d+) \([^)]+\)", path.read_text().splitlines()[0])[1])


def session_alive(name):
    return subprocess.call(["tmux", "has-session", "-t", "lyx_iem_face_"+name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL) == 0


def schedule(stage):
    plan_file = ROOT/(stage+"_plan.json")
    jobs = json.loads(plan_file.read_bytes())["jobs"]
    while True:
        pending = []
        workers = {gpu: [] for gpu in AVAILABLE}
        terminal = {}
        for name in jobs:
            status = ROOT/"logs"/(name+".exit")
            log = ROOT/"logs"/(name+".log")
            if status.is_file():
                terminal[name] = int(status.read_text())
            elif session_alive(name):
                workers[gpu_for(ROOT,name)].append(name)
            elif log.exists():
                raise RuntimeError(f"Run ended without terminal code: {name}")
            else:
                pending.append(name)
        if any(terminal.values()):
            raise RuntimeError(f"Failed run(s): {[(name,code) for name,code in terminal.items() if code]}")
        if len(terminal) == len(jobs):
            print("Complete:", terminal, flush=True)
            return
        for gpu, current in workers.items():
            if not pending or len(current) >= 2:
                continue
            if current:
                resolution = ROOT/"runs"/current[0]/"epochs.jsonl"
                if not resolution.is_file() or not resolution.stat().st_size:
                    continue
            name = pending[0]
            attempt = subprocess.run(["bash", str(LAUNCHER), name, str(gpu), "shared" if current else "empty"],
                                     text=True,capture_output=True,check=False)
            if attempt.returncode:
                if "is occupied" in attempt.stderr:
                    continue
                raise RuntimeError(f"Could not start {name}: {attempt.stderr}")
            pending.pop(0)
            print(f"Started {name} on host GPU {gpu}", flush=True)
        time.sleep(12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen","confirmation"))
    schedule(parser.parse_args().stage)

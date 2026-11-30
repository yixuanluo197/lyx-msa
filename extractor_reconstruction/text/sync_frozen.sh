#!/usr/bin/env bash
# Sync text-only inference bundles and smoke results from the reconstruction host.
set -euo pipefail
destination=${1:?Usage: sync_frozen.sh LOCAL_TEXT_ASSET_ROOT [--wait]}
remote_root=/home/qinjinghui/lyx_extractor_reconstruction_20261130/text
remote="biggpu:$remote_root"
if [[ ${2:-} == --wait ]]; then
    while true; do
        status=0
        ssh -o BatchMode=yes biggpu "
            if test -s '$remote_root/finalization/ready.json'; then exit 0; fi
            if tmux has-session -t lyx_text_finalize 2>/dev/null; then exit 3; fi
            if test -s '$remote_root/finalization/ready.json'; then exit 0; fi
            exit 4" || status=$?
        case $status in
            0) break ;;
            3|255) sleep 30 ;;
            *) printf 'The text finalizer exited; see %s/finalization/finalize.log\n' "$remote_root" >&2
               exit 1 ;;
        esac
    done
elif [[ -n ${2:-} ]]; then
    exit 2
fi
mkdir -p "$destination/frozen" "$destination/final_smoke" "$destination/finalization"
rsync -a "$remote/finalization/ready.json" "$destination/finalization/ready.pending.json"
rsync -a --partial-dir=.rsync-partial --delay-updates "$remote/frozen/" "$destination/frozen/"
rsync -a --partial-dir=.rsync-partial --delay-updates "$remote/release_smoke/" "$destination/final_smoke/"
python3 - "$destination" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
pending = root / "finalization/ready.pending.json"
ready = root / "finalization/ready.json"
result = json.loads(pending.read_bytes())
if result["status"] != "both_formal_text_checkpoints_final_smoke_passed":
    raise ValueError("Remote text smoke acceptance is incomplete")
common = root.parent.parent / "clean_smoke_input_manifest.jsonl"
if hashlib.sha256(common.read_bytes()).hexdigest() != result["smoke_manifest_sha256"]:
    raise ValueError("Shared smoke manifest changed since the remote run")
for remote_name, expected in result["remote_file_sha256"].items():
    local_name = remote_name.replace("release_smoke/", "final_smoke/", 1)
    digest = hashlib.sha256()
    with (root / local_name).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Transfer hash mismatch: {local_name}")
if ready.exists() and ready.read_bytes() != pending.read_bytes():
    raise ValueError("Local text readiness changed after verification")
pending.replace(ready)
print(f"Verified {len(result['remote_file_sha256'])} frozen text asset files")
PY

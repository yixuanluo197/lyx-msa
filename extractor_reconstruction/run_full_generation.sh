#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
code="$repo/extractor_reconstruction"
features="$repo/features_reconstructed"
registry_python=${REGISTRY_PYTHON:-python3}
visual_python="$features/assets/visual/venv/bin/python"
logs="$features/logs/formal"
wait_seconds=0
if [[ ${1:-} == --wait-for-fits && $# == 1 ]]; then
    wait_seconds=28800
elif (( $# )); then
    printf 'Usage: %s [--wait-for-fits]\n' "$0" >&2
    exit 2
fi

mkdir -p "$logs"
exec 9>"$logs/generation.lock"
flock -n 9
state=waiting_for_final_smoke
trap 'exit_status=$?; printf "%s %s exit=%s\n" "$(date -u +%FT%TZ)" "$state" "$exit_status" >>"$logs/generation_state.log"' EXIT

"$registry_python" -B -c 'import numpy'
test -x "$visual_python"
printf '%s %s\n' "$(date -u +%FT%TZ)" "$state" >>"$logs/generation_state.log"

required=(
    "$features/assets/text/finalization/ready.json"
    "$features/assets/audio/final_smoke/smoke_verification.json"
    "$features/assets/visual/final_smoke_evidence.json"
)
deadline=$((SECONDS + wait_seconds))
while :; do
    pending=()
    for receipt in "${required[@]}"; do
        [[ -s $receipt ]] || pending+=("$receipt")
    done
    (( ${#pending[@]} )) || break
    if (( SECONDS >= deadline )); then
        printf 'Awaiting verified final receipt: %s\n' "${pending[@]}" >&2
        exit 1
    fi
    sleep 30
done

state=verifying_final_smoke
if ! "$registry_python" -B -c \
    'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["full_generation_approved"])' \
    "$features/extractor_config.json"; then
    "$registry_python" -B "$code/register_assets.py" --root "$features" --promote \
        --csv "$code/EXTRACTOR_ASSET_MANIFEST.csv"
fi
state=extracting
printf '%s %s\n' "$(date -u +%FT%TZ)" "$state" >>"$logs/generation_state.log"
printf 'Formal extractor freeze recorded at %s UTC\n' "$(date -u +%FT%T)"

"$registry_python" -B "$code/text/run_full_remote.py" "$features" --wait >"$logs/text.log" 2>&1 &
text_pid=$!
bash "$code/audio/run_full.sh" >"$logs/audio.log" 2>&1 &
audio_pid=$!
"$visual_python" -B "$code/visual/run_formal.py" --generation-root "$features" --jobs "${VISUAL_JOBS:-4}" >"$logs/visual.log" 2>&1 &
visual_pid=$!
failures=0
for pid in "$text_pid" "$audio_pid" "$visual_pid"; do
    if ! wait "$pid"; then
        failures=$((failures + 1))
    fi
done
if (( failures )); then
    printf '%s extraction processes failed. See %s.\n' "$failures" "$logs" >&2
    exit 1
fi
state=validating_all_shards
"$registry_python" -B "$code/collect_features.py" --root "$features" \
    --inputs "$features/raw_input_manifest.jsonl" --mode full --output "$features/feature_manifest.json"
state=complete

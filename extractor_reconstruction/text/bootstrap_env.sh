#!/usr/bin/env bash
# Usage: bootstrap_env.sh /path/to/python3.10 /path/to/text/assets/runtime
set -euo pipefail
py=$1
runtime=$2
mkdir -p "$runtime/python" "$runtime/tmp"
rt="$(realpath "$runtime/python")"
"$py" -m pip install --target "$rt" --no-deps --no-cache-dir \
  'Cython==0.29.37' 'hydra-core==1.0.7' 'antlr4-python3-runtime==4.8' \
  'bitarray==2.9.3' 'sacrebleu==2.4.2' 'PyYAML==6.0.2' 'regex==2024.11.6' \
  'portalocker==2.10.1' 'colorama==0.4.6' 'tabulate==0.9.0' 'lxml==5.3.0' \
  'typing-extensions==4.12.2'
# OmegaConf 2.0.6 declares invalid modern pip syntax PyYAML>=5.1.*. Its
# exact wheel can be verified and unpacked since runtime deps are pinned above.
"$py" -B - "$rt" <<'PY'
import hashlib
import io
import json
import sys
import urllib.request
import zipfile

with urllib.request.urlopen("https://pypi.org/pypi/omegaconf/2.0.6/json", timeout=25) as stream:
    metadata = json.load(stream)
wheel = next(item for item in metadata["urls"] if item["filename"].endswith(".whl"))
with urllib.request.urlopen(wheel["url"], timeout=25) as stream:
    payload = stream.read()
if hashlib.sha256(payload).hexdigest() != wheel["digests"]["sha256"]:
    raise ValueError("Incorrect legacy OmegaConf wheel digest")
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(sys.argv[1])
print("OmegaConf wheel SHA-256:", wheel["digests"]["sha256"])
PY
PYTHONPATH="$rt" TMPDIR="$(realpath "$runtime/tmp")" MAX_JOBS=2 \
  "$py" -m pip install --target "$rt" --no-cache-dir --no-deps --no-build-isolation 'fairseq==0.12.2'
PYTHONPATH="$rt" "$py" -B -c 'import fairseq, numpy, torch; print("Runtime", fairseq.__version__, torch.__version__, numpy.__version__)'

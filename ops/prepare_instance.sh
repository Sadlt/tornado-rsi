#!/usr/bin/env bash
# Rebuild the isolated Python package overlay used for the 4x4090 BF16 run.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash ops/prepare_instance.sh
       RSI_PROJECT_ROOT=/path/to/project RSI_MODEL_DIR=/path/to/Qwen3-VL-8B-Instruct bash ops/prepare_instance.sh

Run on a Linux GPU instance with Bash, flock, and the recorded conda base:
Python 3.11.13, torch 2.8.0+cu126, torchvision 0.23.0+cu126, NumPy 2.3.2, Pillow 11.0.0.
The original image reported driver 575.64.05. Keep its standard Python dependencies
(including jinja2, PyYAML, packaging, requests, filelock, fsspec, psutil, tqdm).
The script does not install into /opt/conda. It verifies the base and official local
model, installs the six pinned overlay packages, and writes PROJECT/ops/env.sh.

Optional environment variables:
  RSI_PROJECT_ROOT   operation root for data/, runs/, ops/ (auto-detect from script)
  RSI_BASE_PYTHON    executable from the matching image (default /opt/conda/bin/python)
  RSI_SHARED_ROOT   shared mount containing model/Qwen3-VL-8B-Instruct (auto-detect)
  RSI_MODEL_DIR     local cached or shared copy of the pinned official 8B model
  RSI_RUNTIME_DIR   writable instance-local directory (default /workspace/tornado-rsi)
  RSI_WHEELHOUSE    optional local wheel directory; pip uses it without network access

Once ready: source /path/to/project/ops/env.sh
Then use "$PY" for Python, "$M" for --model, and "$PRJ" for the project root.
The setup verifies CUDA availability and reads about 17.4 GB to verify the model.
EOF
}

case "${1-}" in
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

script_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ $(basename "$script_root") == code && ( -d "$script_root/../ops" || -d "$script_root/../data/buildings" ) ]]; then
    script_root=$(cd "$script_root/.." && pwd -P)
fi
project=$(cd "${RSI_PROJECT_ROOT:-$script_root}" && pwd -P)
py=${RSI_BASE_PYTHON:-/opt/conda/bin/python}
runtime=${RSI_RUNTIME_DIR:-/workspace/tornado-rsi}
shared=${RSI_SHARED_ROOT:-}
if [[ -z "$shared" && -z "${RSI_MODEL_DIR:-}" ]]; then
    for start in "$project" "$HOME"; do
        probe=$start
        while [[ "$probe" != / ]]; do
            if [[ -f "$probe/model/Qwen3-VL-8B-Instruct/config.json" ]]; then shared=$probe; break 2; fi
            probe=$(dirname "$probe")
        done
    done
fi
if [[ -z "${RSI_MODEL_DIR:-}" && -z "$shared" ]]; then
    echo 'Set RSI_MODEL_DIR or RSI_SHARED_ROOT to the existing official 8B snapshot.' >&2
    exit 1
fi
model=$(cd "${RSI_MODEL_DIR:-$shared/model/Qwen3-VL-8B-Instruct}" && pwd -P)
if [[ ! -x "$py" ]]; then echo 'Set RSI_BASE_PYTHON to a matching conda Python executable.' >&2; exit 1; fi
py=$(cd "$(dirname "$py")" && pwd -P)/$(basename "$py")
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH

"$py" - "$model" <<'PY'
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

if sys.version_info[:3] != (3, 11, 13):
    raise SystemExit(f"Expected Python 3.11.13; found {sys.version.split()[0]}")
for name, expected in {"torch":"2.8.0+cu126", "torchvision":"0.23.0+cu126",
                       "numpy":"2.3.2", "Pillow":"11.0.0"}.items():
    if version(name) != expected:
        raise SystemExit(f"Base image mismatch: {name}={version(name)}, expected {expected}")
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulated=False):
    raise SystemExit("CUDA and native BF16 are required for the formal run")
print(f"CUDA {torch.version.cuda}, {torch.cuda.device_count()} visible GPUs, first: {torch.cuda.get_device_name(0)}")
root = Path(sys.argv[1])
revision = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
manifest = root / "DOWNLOAD_SHA256.json"
if manifest.exists():
    identity = json.loads(manifest.read_bytes())
    if identity.get("repo_id") != "Qwen/Qwen3-VL-8B-Instruct" or identity.get("revision") != revision:
        raise SystemExit("Wrong model repository or revision in DOWNLOAD_SHA256.json")
if (root / "adapter_config.json").exists():
    raise SystemExit("The selected directory contains a LoRA adapter")
names = ["chat_template.json", "config.json", "generation_config.json", "merges.txt",
         "model.safetensors.index.json", "preprocessor_config.json", "tokenizer.json",
         "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json"]
names += [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
hashes = hashlib.sha256()
for name in sorted(names):
    with (root / name).open("rb") as f:
        token = hashlib.file_digest(f, "sha256").hexdigest()
    hashes.update(f"{token}  {name}\n".encode())
if hashes.hexdigest() != "d8b8b0fe2ef8773cd89dffd171901dc74f3afa60278884689d51e3ead8210783":
    raise SystemExit("Model shards, processor or tokenizer differ from the recorded official revision")
print(f"Verified all 14 model/processor files at {revision}")
PY

mkdir -p "$runtime" "$project/ops"
runtime=$(cd "$runtime" && pwd -P)
exec 9>"$runtime/.rsi-setup.lock"
flock 9
overlay="$runtime/packages-4090-py311-v1"
pins=(transformers==4.57.3 accelerate==1.12.0 huggingface-hub==0.36.0
      tokenizers==0.22.1 safetensors==0.8.0 regex==2026.12.8)
verify_overlay() {
    PYTHONPATH="$1" "$py" - "${pins[@]}" <<'PY'
import sys
from importlib.metadata import version
from packaging.requirements import Requirement
for pin in sys.argv[1:]:
    req = Requirement(pin)
    if version(req.name) not in req.specifier:
        raise SystemExit(f"Overlay mismatch: {req.name}={version(req.name)}, expected {req.specifier}")
import accelerate, fsspec, jinja2, psutil, regex, requests, torchvision, yaml
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
print("Verified", ", ".join(sys.argv[1:]))
PY
}
if [[ ! -d "$overlay" ]]; then
    stage=$(mktemp -d "$runtime/.rsi-packages.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    index=()
    if [[ -n "${RSI_WHEELHOUSE:-}" ]]; then index=(--no-index --find-links "$RSI_WHEELHOUSE"); fi
    "$py" -m pip install --disable-pip-version-check --no-deps --only-binary=:all: \
        "${index[@]}" --target "$stage" "${pins[@]}"
    verify_overlay "$stage"
    mv -T -- "$stage" "$overlay"
    trap - EXIT
else
    verify_overlay "$overlay"
fi
# A raw Hugging Face download may omit the project's local checksum manifest.
# The backend recognizes the official revision as a directory name in that case.
revision=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
if [[ ! -f "$model/DOWNLOAD_SHA256.json" && $(basename "$model") != "$revision" ]]; then
    alias_root="$runtime/model-refs/$(printf '%s' "$model" | sha256sum | cut -c1-24)"
    mkdir -p "$alias_root"
    if [[ ! -e "$alias_root/$revision" ]]; then ln -s -- "$model" "$alias_root/$revision"; fi
    if [[ ! "$alias_root/$revision" -ef "$model" ]]; then echo 'Conflicting runtime model alias' >&2; exit 1; fi
    model="$alias_root/$revision"
fi
env_tmp=$(mktemp "$project/ops/.env.sh.XXXXXXXX")
trap 'rm -f -- "$env_tmp"' EXIT
{
    printf 'export PRJ=%q\nexport PY=%q\nexport M=%q\nexport PYTHONPATH=%q\n' "$project" "$py" "$model" "$overlay"
    if [[ -n "$shared" ]]; then printf 'export BASE=%q\n' "$shared"; fi
    printf '%s\n' 'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1' \
        'export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1'
} > "$env_tmp"
mv -fT -- "$env_tmp" "$project/ops/env.sh"
trap - EXIT
printf 'Ready. Run: source %q\n' "$project/ops/env.sh"

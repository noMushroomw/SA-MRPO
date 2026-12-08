#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
GDPO_COMMIT=4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115

pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r "$ROOT/requirements.txt"
pip install flash-attn==2.6.3 --no-build-isolation

mkdir -p "$ROOT/third_party"
if [ ! -d "$ROOT/third_party/GDPO" ]; then
  git clone https://github.com/NVlabs/GDPO.git "$ROOT/third_party/GDPO"
fi
cd "$ROOT/third_party/GDPO"
git checkout -q "$GDPO_COMMIT"
if ! git apply --reverse --check --unidiff-zero "$ROOT/patches/verl_gdpo.patch" 2>/dev/null; then
  git apply --unidiff-zero "$ROOT/patches/verl_gdpo.patch"
fi

pip install -e "$ROOT/third_party/GDPO/verl-GDPO" --no-deps
pip install -e "$ROOT" --no-deps

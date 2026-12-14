#!/usr/bin/env bash
set -euo pipefail

cd /workspace
export HF_HOME=/workspace/huggingface
export UV_CACHE_DIR=/tmp/batch-lab-uv-cache
LAB_ENV=/opt/batch-lab-venv
LAB_SOURCE=/opt/vllm
SOURCE_COMMIT=8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13
export VLLM_USE_PRECOMPILED=1
export VLLM_PRECOMPILED_WHEEL_COMMIT="$SOURCE_COMMIT"
export VLLM_PRECOMPILED_WHEEL_VARIANT=cu132
export PATH="$HOME/.local/bin:$PATH"
mkdir -p batch-invariant-lab/results
exec > >(tee -a batch-invariant-lab/results/setup.log) 2>&1
date -u
nvidia-smi
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -d "$LAB_SOURCE/.git" ]; then
    if [ -s /workspace/vllm-baseline-source.tar.gz ]; then
        mkdir -p "$LAB_SOURCE"
        tar --no-same-owner -xzf /workspace/vllm-baseline-source.tar.gz -C "$LAB_SOURCE"
    else
        git init "$LAB_SOURCE"
        git -C "$LAB_SOURCE" remote add origin https://github.com/vllm-project/vllm.git
        git -C "$LAB_SOURCE" fetch --depth 1 origin "$SOURCE_COMMIT"
        git -C "$LAB_SOURCE" checkout --detach FETCH_HEAD
    fi
fi
cd "$LAB_SOURCE"
test "$(git rev-parse HEAD)" = "$SOURCE_COMMIT"
if [ ! -x "$LAB_ENV/bin/python" ]; then
    uv venv --python 3.14.8 "$LAB_ENV"
fi
if [ -s /workspace/batch-invariant-lab/results/dependencies.txt ]; then
    VLLM_USE_PRECOMPILED=1 uv pip install --python "$LAB_ENV/bin/python" -r /workspace/batch-invariant-lab/results/dependencies.txt --torch-backend=auto
else
    VLLM_USE_PRECOMPILED=1 uv pip install --python "$LAB_ENV/bin/python" -e . --torch-backend=auto
fi
"$LAB_ENV/bin/python" --version
"$LAB_ENV/bin/python" -c 'import torch, vllm; print("torch", torch.__version__); print("vllm", vllm.__version__); print("source", vllm.__file__); print("gpu", torch.cuda.get_device_name())'
uv pip freeze --python "$LAB_ENV/bin/python" > /workspace/batch-invariant-lab/results/dependencies-current.txt
if [ ! -s /workspace/batch-invariant-lab/results/dependencies.txt ]; then
    cp /workspace/batch-invariant-lab/results/dependencies-current.txt /workspace/batch-invariant-lab/results/dependencies.txt
fi
git rev-parse HEAD > /workspace/batch-invariant-lab/results/vllm-commit.txt
if [ ! -s /workspace/batch-invariant-lab/results/model-revision.txt ]; then
    printf '%s\n' 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e > /workspace/batch-invariant-lab/results/model-revision.txt
fi
date -u
echo SETUP_COMPLETE

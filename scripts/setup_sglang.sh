#!/usr/bin/env bash
set -euo pipefail

# Run inside miniflashinfer-a100 after mounting/cloning the pinned SGLang tree.
sglang_dir="${1:-/workspace/sglang}"
repo_dir="/workspace/miniFlashinfer"

if [[ ! -d "${sglang_dir}/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git "${sglang_dir}"
fi
git -C "${sglang_dir}" fetch --depth 1 origin b501311fa147c05fa45e45d318417ba285d85bc8
git -C "${sglang_dir}" checkout --detach b501311fa147c05fa45e45d318417ba285d85bc8
if git -C "${sglang_dir}" apply --check "${repo_dir}/patches/sglang-mini-flashinfer.patch"; then
  git -C "${sglang_dir}" apply "${repo_dir}/patches/sglang-mini-flashinfer.patch"
elif ! git -C "${sglang_dir}" apply --reverse --check "${repo_dir}/patches/sglang-mini-flashinfer.patch"; then
  echo "Patch does not match the pinned SGLang tree" >&2
  exit 1
fi

# The runtime path does not need the optional Rust control-plane extensions.
# Install the package without re-solving its very broad accelerator dependency
# matrix, then add the imports required by dense text-only model serving.
SGLANG_BUILD_RUST_EXTS=none python3 -m pip install --break-system-packages \
  --no-deps -e "${sglang_dir}/python"
python3 -m pip install --break-system-packages \
  apache-tvm-ffi==0.1.11 cuda-tile==1.6.0rc5 \
  aiohttp blobfile==3.0.0 build compressed-tensors datasets distro easydict einops \
  fastapi gguf interegular ipython llguidance mistral-common modelscope msgspec \
  numba==0.65.1 nvidia-cutlass-dsl[cu13]==4.6.2 openai==2.6.1 orjson outlines==0.1.11 partial-json-parser pillow prometheus-client \
  psutil pybase64 pydantic python-multipart pyzmq requests scipy sentencepiece \
  setproctitle soundfile==0.13.1 tiktoken timm==1.0.16 torch-memory-saver torchao==0.17.0 tqdm \
  transformers==5.12.1 uvicorn uvloop watchfiles xgrammar==0.2.1 xxhash zstandard

python3 - <<'PY'
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.server_args import ATTENTION_BACKEND_CHOICES

assert "mini_flashinfer" in ATTENTION_BACKENDS
assert "mini_flashinfer" in ATTENTION_BACKEND_CHOICES
print("SGLang mini_flashinfer backend registered")
PY

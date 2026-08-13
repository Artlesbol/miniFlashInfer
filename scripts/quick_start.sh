#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-smoke}"

usage() {
  cat <<'EOF'
Usage: bash scripts/quick_start.sh [smoke|benchmark]

  smoke      Qwen3-0.6B across four scales, including 1024-token decode (default)
  benchmark  available models at 128 input / 256 output, 16 requests

Environment overrides:
  QWEN_SMALL_MODEL  default: Qwen/Qwen3-0.6B
  QWEN_8B_MODEL     default: Qwen/Qwen3-8B
  LLAMA_MODEL       default: meta-llama/Llama-3.1-8B-Instruct
  HF_TOKEN          when unset, benchmark mode skips Llama entirely
  MEM_FRACTION      SGLang static-memory fraction (default: 0.80)
  QUICK_RESULTS_DIR result directory (default: timestamped directory)
EOF
}

if [[ "${mode}" != "smoke" && "${mode}" != "benchmark" ]]; then
  usage >&2
  exit 2
fi
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "quick_start.sh requires Linux with an NVIDIA GPU." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi was not found; install a working NVIDIA driver first." >&2
  exit 1
fi
if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  echo "git and curl are required." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[quick start] Installing uv..."
  installer="$(mktemp)"
  trap 'rm -f "${installer}"' EXIT
  curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh -o "${installer}"
  sh "${installer}" --quiet
  export PATH="${UV_INSTALL_DIR:-${HOME}/.local/bin}:${PATH}"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "uv was installed but is not on PATH." >&2
  exit 1
fi

cd "${repo_root}"
# Xet can be dramatically slower or stall behind some data-center proxies.
# Prefer Hugging Face Hub's ordinary resumable HTTP downloader for a reliable
# first run on an otherwise empty machine. Users can explicitly override this.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
echo "[quick start] Creating the isolated Python 3.12 environment..."
uv python install 3.12
uv sync --python 3.12
# Activation only affects this script; uv run below also guarantees that every
# command uses the same project environment.
source "${repo_root}/.venv/bin/activate"

echo "[quick start] Installing the pinned CUDA/SGLang runtime..."
uv pip install --python "${repo_root}/.venv/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  torch==2.13.0 pytest sglang-kernel==0.4.6.post1
# FlashInfer 0.6.17's metadata pins cuda-python 12.9, while Torch 2.13 uses
# cuda-bindings 13.x. They coexist in the upstream SGLang image, but a clean uv
# resolver correctly rejects that stale metadata combination. Install the wheel
# itself without dependencies, then install its runtime dependencies below
# against the CUDA 13 environment selected by Torch.
uv pip install --python "${repo_root}/.venv/bin/python" \
  --no-deps "flashinfer-python[cu13]==0.6.17"
uv pip install --python "${repo_root}/.venv/bin/python" \
  apache-tvm-ffi==0.1.11 cuda-tile==1.6.0rc5 \
  click einops nccl4py ninja numpy nvidia-cudnn-frontend nvidia-ml-py packaging tabulate \
  aiohttp blobfile==3.0.0 build compressed-tensors datasets distro easydict einops \
  fastapi gguf interegular ipython llguidance mistral-common modelscope msgspec \
  numba==0.65.1 nvidia-cutlass-dsl[cu13]==4.6.2 openai==2.6.1 orjson \
  outlines==0.1.11 partial-json-parser pillow prometheus-client psutil pybase64 \
  pydantic python-multipart pyzmq requests scipy sentencepiece setproctitle \
  soundfile==0.13.1 tiktoken timm==1.0.16 torch-memory-saver torchao==0.17.0 \
  tqdm transformers==5.12.1 uvicorn uvloop watchfiles xgrammar==0.2.1 xxhash zstandard

echo "[quick start] Fetching and patching the pinned SGLang source..."
bash "${repo_root}/scripts/fetch_upstreams.sh"
sglang_dir="${repo_root}/third_party/sglang"
patch_file="${repo_root}/patches/sglang-mini-flashinfer.patch"
if git -C "${sglang_dir}" apply --check "${patch_file}" 2>/dev/null; then
  git -C "${sglang_dir}" apply "${patch_file}"
elif ! git -C "${sglang_dir}" apply --reverse --check "${patch_file}" 2>/dev/null; then
  echo "The miniFlashInfer patch does not match the pinned SGLang source." >&2
  exit 1
fi
SGLANG_BUILD_RUST_EXTS=none uv pip install \
  --python "${repo_root}/.venv/bin/python" --no-deps -e "${sglang_dir}/python"

QUICK_START_MODE="${mode}" uv run --no-sync python - <<'PY'
import os
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access an NVIDIA GPU.")
major, minor = torch.cuda.get_device_capability()
if major < 8:
    raise SystemExit("miniFlashInfer BF16 kernels require an Ampere (SM80) or newer GPU.")
total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"[quick start] GPU: {torch.cuda.get_device_name(0)}, SM {major}.{minor}, {total_gib:.1f} GiB")
if os.environ["QUICK_START_MODE"] == "benchmark" and total_gib < 22:
    print("[quick start] WARNING: the two 8B BF16 models normally require a >=24 GiB GPU.")
PY
uv run --no-sync python -m pytest -q tests

qwen_small_model="${QWEN_SMALL_MODEL:-Qwen/Qwen3-0.6B}"
qwen_8b_model="${QWEN_8B_MODEL:-Qwen/Qwen3-8B}"
llama_model="${LLAMA_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
mem_fraction="${MEM_FRACTION:-0.80}"
results_dir="${QUICK_RESULTS_DIR:-${repo_root}/benchmark/results/quick-start-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "${results_dir}"

run_workload() {
  local label="$1"
  local model="$2"
  local workload="$3"
  local input_len="$4"
  local output_len="$5"
  local requests="$6"
  local warmup_requests="$7"
  local batch_size="$8"
  local backend output
  echo "[quick start] Testing ${label}/${workload}: ${model}"
  for backend in flashinfer mini_flashinfer; do
    output="${results_dir}/${label}-${workload}-${backend}.json"
    uv run --no-sync python benchmark/bench_sglang.py \
      --model "${model}" --backend "${backend}" \
      --input-len "${input_len}" --output-len "${output_len}" \
      --requests "${requests}" --warmup-requests "${warmup_requests}" \
      --batch-size "${batch_size}" --mem-fraction-static "${mem_fraction}" \
      --output "${output}"
  done
  uv run --no-sync python benchmark/compare_e2e.py \
    "${results_dir}/${label}-${workload}-flashinfer.json" \
    "${results_dir}/${label}-${workload}-mini_flashinfer.json" \
    | tee "${results_dir}/${label}-${workload}-comparison.json"
}

if [[ "${mode}" == "smoke" ]]; then
  # Only the public 0.6B checkpoint is used, so smoke never needs a token.
  # The long decode case executes 1024 autoregressive decode steps per request.
  run_workload qwen3-0.6b "${qwen_small_model}" short 128 256 32 8 8
  run_workload qwen3-0.6b "${qwen_small_model}" decode-heavy 128 1024 16 8 8
  run_workload qwen3-0.6b "${qwen_small_model}" medium 1024 256 16 4 4
  run_workload qwen3-0.6b "${qwen_small_model}" prefill-heavy 4096 128 8 2 2
else
  run_workload qwen3-0.6b "${qwen_small_model}" decode 128 256 16 4 4
  run_workload qwen3-8b "${qwen_8b_model}" decode 128 256 16 2 2
  if [[ -n "${HF_TOKEN:-}" ]]; then
    run_workload llama-3.1-8b "${llama_model}" decode 128 256 16 2 2
  else
    echo "[quick start] HF_TOKEN is unset; skipping Llama-3.1-8B."
  fi
fi

echo "[quick start] Done. Results: ${results_dir}"

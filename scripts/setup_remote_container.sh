#!/usr/bin/env bash
set -euo pipefail

# Run inside the persistent miniflashinfer-a100 container. Versions mirror the
# pinned SGLang source baseline; keep this file as the environment lock record.
if [[ ! -f /usr/include/python3.12/Python.h ]]; then
  apt-get update
  apt-get install -y --no-install-recommends python3.12-dev gcc
  rm -rf /var/lib/apt/lists/*
fi
if ! python3 -m pip --version >/dev/null 2>&1; then
  if ! python3 -m ensurepip --upgrade; then
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    python3 /tmp/get-pip.py --break-system-packages
    rm /tmp/get-pip.py
  fi
fi
pip_install=(python3 -m pip install --break-system-packages)
"${pip_install[@]}" --upgrade pip setuptools wheel
"${pip_install[@]}" \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  torch==2.13.0 pytest
"${pip_install[@]}" \
  "flashinfer-python[cu13]==0.6.17" \
  sglang-kernel==0.4.6.post1
"${pip_install[@]}" -e /workspace/miniFlashinfer

python3 - <<'PY'
import flashinfer
import torch
import triton

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__)
print("flashinfer", flashinfer.__version__)
print("gpu", torch.cuda.get_device_name())
PY

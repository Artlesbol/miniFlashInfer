#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
vendor_dir="${repo_root}/third_party"

mkdir -p "${vendor_dir}"

clone_pinned() {
  local url="$1"
  local commit="$2"
  local destination="$3"

  if [[ ! -d "${destination}/.git" ]]; then
    git clone --filter=blob:none --no-checkout "${url}" "${destination}"
  fi
  git -C "${destination}" fetch --depth 1 origin "${commit}"
  git -C "${destination}" checkout --detach "${commit}"
}

clone_pinned \
  https://github.com/flashinfer-ai/flashinfer.git \
  fb5a69a982a4a5b846558735746e5bc5fc5805fd \
  "${vendor_dir}/flashinfer"

clone_pinned \
  https://github.com/sgl-project/sglang.git \
  b501311fa147c05fa45e45d318417ba285d85bc8 \
  "${vendor_dir}/sglang"

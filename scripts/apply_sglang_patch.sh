#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sglang_dir="${1:-${repo_root}/third_party/sglang}"

patch_file="${repo_root}/patches/sglang-mini-flashinfer.patch"
if git -C "${sglang_dir}" apply --check "${patch_file}"; then
  git -C "${sglang_dir}" apply "${patch_file}"
elif git -C "${sglang_dir}" apply --reverse --check "${patch_file}"; then
  echo "SGLang mini_flashinfer patch is already applied"
else
  echo "Patch does not match the pinned SGLang tree" >&2
  exit 1
fi

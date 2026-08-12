#!/usr/bin/env bash
set -euo pipefail

remote_host="A100-llb"
container="miniflashinfer-a100"
image="flagfft-dev-ubuntu2404:v1"
remote_workspace="/rjs/llb/miniFlashinfer"

remote_uid="$(ssh "${remote_host}" 'id -u')"
remote_gid="$(ssh "${remote_host}" 'id -g')"
ssh "${remote_host}" "mkdir -p '${remote_workspace}'"

if ! ssh "${remote_host}" "docker inspect '${container}' >/dev/null 2>&1"; then
  ssh "${remote_host}" \
    "docker run -d --gpus all --name '${container}' --ipc=host --network=host -v '${remote_workspace}:/workspace/miniFlashinfer' -v /rjs/data:/models:ro -w /workspace/miniFlashinfer '${image}' sleep infinity"
else
  ssh "${remote_host}" "docker start '${container}' >/dev/null"
fi
ssh "${remote_host}" "docker exec '${container}' chown -R '${remote_uid}:${remote_gid}' /workspace/miniFlashinfer"
rsync -az --delete \
  --exclude .git --exclude third_party/flashinfer --exclude third_party/sglang \
  ./ "${remote_host}:${remote_workspace}/"

ssh "${remote_host}" "docker exec '${container}' bash /workspace/miniFlashinfer/scripts/setup_remote_container.sh"
ssh "${remote_host}" "docker exec '${container}' python3 -m pytest -q /workspace/miniFlashinfer/tests"

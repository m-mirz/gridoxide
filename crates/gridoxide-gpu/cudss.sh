#!/usr/bin/env bash
# Checks and tests this crate's `cuda` feature against a pinned cuDSS 1.0.0:
#
#   cudss.sh check   type-checks it, on a machine without CUDA too: against the
#                    headers in cuda/stub, without compiling the kernels
#   cudss.sh test    runs the tests, which needs an NVIDIA GPU and the CUDA 12
#                    toolkit in CUDA_HOME (default /usr/local/cuda)
#   cudss.sh fetch   only prints where cuDSS is, for CUDSS_DIR
#
# Each downloads cuDSS from NVIDIA's redistributable archive to target/ if it is
# not there. docker/gpu/Dockerfile pins the same archive.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
archive=libcudss-linux-x86_64-1.0.0.35_cuda12-archive
sha=b8c882c3ebc8b319886f5a06e74311c5eea09846925ba5a19892de4921201746

export CUDSS_DIR="$repo/target/cudss/$archive"
if [ ! -d "$CUDSS_DIR" ]; then
  mkdir -p "$repo/target/cudss"
  cd "$repo/target/cudss"
  curl -fsSL -o "$archive.tar.xz" \
    "https://developer.download.nvidia.com/compute/cudss/redist/libcudss/linux-x86_64/$archive.tar.xz"
  echo "$sha  $archive.tar.xz" | sha256sum -c - >&2
  tar -xJf "$archive.tar.xz"
fi
cd "$repo"

case "${1:-}" in
  fetch) echo "$CUDSS_DIR" ;;
  check)
    CUDA_INCLUDE_DIR="$repo/crates/gridoxide-gpu/cuda/stub" GRIDOXIDE_GPU_NO_NVCC=1 \
      cargo clippy -p gridoxide-gpu --features cuda --all-targets
    ;;
  test)
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    # A distribution's CUDA package (Ubuntu's nvidia-cuda-toolkit) has its
    # headers in /usr/include, not under CUDA_HOME.
    if [ -z "${CUDA_INCLUDE_DIR:-}" ] && [ ! -f "$CUDA_HOME/include/cuda_runtime.h" ] \
      && [ -f /usr/include/cuda_runtime.h ]; then
      export CUDA_INCLUDE_DIR=/usr/include
    fi
    cargo test --release -p gridoxide-gpu --features cuda
    ;;
  *) echo "usage: $0 check|test|fetch" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# Download a pinned llama.cpp release (prebuilt Linux x64 binaries) into tools/llama.cpp/
# (git-ignored) and point tools/llama.cpp/current at it, where serve.sh looks first.
# Pinned, so every run of the experiments uses the same llama.cpp build.
#
# Usage, from the repository root (Linux / WSL):
#   bash scripts/llm/install_llama_cpp.sh          # auto: cuda-12.8 with an NVIDIA GPU, else cpu
#   bash scripts/llm/install_llama_cpp.sh cpu      # or: cuda-12.8, vulkan
# LLAMA_CPP_TAG overrides the pinned release. b13043 because it is also published as the
# Docker image that Metacentrum runs (scripts/metacentrum/), so both use the same build.
#
# Why cuda-12.8 for every NVIDIA GPU: its kernels cover compute capability 5.0 and newer
# (older cards such as Pascal / GTX 10xx as PTX, which the driver compiles on first use);
# the CUDA 13 build starts at Turing (7.5). Checked below before downloading:
#   * NVIDIA driver >= 570.26 (needed to compile CUDA 12.8 PTX),
#   * glibc >= 2.39: the CUDA builds are made on Ubuntu 24.04 (cpu and vulkan on 22.04).
# The CUDA runtime (libcudart, libcublas) is a second archive, unpacked next to the binaries.
set -euo pipefail

TAG="${LLAMA_CPP_TAG:-b13043}"
VARIANT="${1:-auto}"
RELEASE="https://github.com/ggml-org/llama.cpp/releases/download/$TAG"

fail() {
    echo "error: $*" >&2
    exit 1
}
version_ge() { # version_ge A B: is version A >= version B?
    [[ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n 1)" == "$2" ]]
}
query_gpu() {
    nvidia-smi --query-gpu="$1" --format=csv,noheader | head -n 1
}

GPU_CC=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --list-gpus >/dev/null 2>&1; then
    GPU_NAME="$(query_gpu name)"
    GPU_CC="$(query_gpu compute_cap)"
    DRIVER="$(query_gpu driver_version)"
    echo "NVIDIA GPU: $GPU_NAME, compute capability $GPU_CC, driver $DRIVER"
fi

if [[ "$VARIANT" == auto ]]; then
    if [[ -n "$GPU_CC" ]]; then VARIANT=cuda-12.8; else VARIANT=cpu; fi
    echo "variant: $VARIANT"
fi
case "$VARIANT" in
    cpu) ASSET="llama-$TAG-bin-ubuntu-x64.tar.gz" ;;
    vulkan | cuda-12.8) ASSET="llama-$TAG-bin-ubuntu-$VARIANT-x64.tar.gz" ;;
    *) fail "unknown variant '$VARIANT' (auto, cpu, cuda-12.8, vulkan)" ;;
esac

if [[ "$VARIANT" == cuda-12.8 ]]; then
    [[ -n "$GPU_CC" ]] || fail "no NVIDIA GPU found (nvidia-smi)"
    version_ge "$GPU_CC" 5.0 ||
        fail "$GPU_NAME (compute capability $GPU_CC) is too old for CUDA 12: use 'cpu' or 'vulkan'"
    version_ge "$DRIVER" 570.26 ||
        fail "NVIDIA driver $DRIVER is too old for CUDA 12.8 (needs >= 570.26): update the driver"
    GLIBC="$(getconf GNU_LIBC_VERSION | awk '{print $2}')"
    version_ge "$GLIBC" 2.39 ||
        fail "the CUDA build needs glibc >= 2.39 (Ubuntu 24.04), this system has $GLIBC"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOLS="$ROOT/tools/llama.cpp"
DEST="$TOOLS/$TAG-$VARIANT"
rm -rf "$DEST"
mkdir -p "$DEST"

download() { # download ASSET DIR: fetch a release archive and unpack it into DIR
    echo "downloading $RELEASE/$1"
    curl --fail --location --retry 3 "$RELEASE/$1" | tar -xz -C "$2"
}

download "$ASSET" "$DEST"
SERVER="$(find "$DEST" -name llama-server -type f | head -n 1)"
[[ -n "$SERVER" ]] || fail "no llama-server in $ASSET"
BIN="$(dirname "$SERVER")"

if [[ "$VARIANT" == cuda-* ]]; then
    mkdir -p "$DEST/cudart"
    download "cudart-llama-$TAG-bin-ubuntu-$VARIANT-x64.tar.gz" "$DEST/cudart"
    find "$DEST/cudart" -name 'lib*.so*' -exec cp {} "$BIN/" \;
fi

ln -sfn "$BIN" "$TOOLS/current"
echo "installed: $TOOLS/current -> $BIN"
"$TOOLS/current/llama-server" --version
"$TOOLS/current/llama-server" --list-devices # the GPU should be listed here

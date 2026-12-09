#!/usr/bin/env bash
# Run compilation_cost/reproduce.py (Table 8) in the artifact image with the
# AArch64 cross-compilation SDKs mounted where the full-build mode looks for
# them. The SDKs are not part of the image; give their host paths:
#   LL_DOCKER_SBSA_CUDA_TARGET  CUDA 12.6 SBSA target, e.g. /usr/local/cuda-12.6/targets/sbsa-linux
#                               (mounted at the same path in the image, where nvcc -target-dir finds it)
#   LL_DOCKER_CUDNN_INCLUDE     directory containing the AArch64 cudnn.h   (-> /sdk/cudnn/include)
#   LL_DOCKER_CUDNN_LIB         directory containing the AArch64 libcudnn.so (-> /sdk/cudnn/lib)
#   LL_DOCKER_CUTENSORNET_ROOT  AArch64 cuQuantum root with include/cutensornet.h and
#                               lib/libcutensornet.so, lib/libcutensor.so; its parent directory is
#                               mounted at /sdk/cutensornet-root so relative links such as the pip
#                               layout's cuquantum/lib/libcutensor.so -> ../../cutensor/lib resolve.
#                               Not needed when only ATen inputs are selected.
# Optional:
#   LL_DOCKER_IMAGE             image (default looplibrarian:artifact)
#   LL_DOCKER_NAME              container name
#   LL_DOCKER_CONFIG            config.json to mount over the image's
#   LL_DOCKER_COMPILER_SCRIPTS  directory mounted read-only over the compiler's
#                               scripts/correctness (testing a compiler change)
# Usage: compilation_cost/docker_run.sh [reproduce.py options]
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
IMAGE=${LL_DOCKER_IMAGE:-looplibrarian:artifact}
COMPILER=/opt/looplibrarian/third_party/Polygeist
missing=()
for VARIABLE in LL_DOCKER_SBSA_CUDA_TARGET LL_DOCKER_CUDNN_INCLUDE LL_DOCKER_CUDNN_LIB; do
    if [[ -z ${!VARIABLE:-} || ! -d ${!VARIABLE} ]]; then missing+=("$VARIABLE"); fi
done
if [[ -n ${LL_DOCKER_CUTENSORNET_ROOT:-} && ! -d $LL_DOCKER_CUTENSORNET_ROOT ]]; then
    missing+=(LL_DOCKER_CUTENSORNET_ROOT)
fi
if (( ${#missing[@]} )); then
    echo "Set ${missing[*]} to existing host directories of the AArch64 SDKs (see the header of $0)." >&2
    exit 2
fi
ARGS=(--rm --init --user "$(id -u):$(id -g)" -e HOME=/tmp
      -e LL_ARTIFACT_CONFIG=/opt/looplibrarian/config.json
      -v "$ROOT:$ROOT" -w "$ROOT"
      -v "$(realpath "$LL_DOCKER_SBSA_CUDA_TARGET"):/usr/local/cuda-12.6/targets/sbsa-linux:ro"
      -v "$(realpath "$LL_DOCKER_CUDNN_INCLUDE"):/sdk/cudnn/include:ro"
      -v "$(realpath "$LL_DOCKER_CUDNN_LIB"):/sdk/cudnn/lib:ro")
if [[ -n ${LL_DOCKER_CUTENSORNET_ROOT:-} ]]; then
    CUTENSORNET=$(realpath "$LL_DOCKER_CUTENSORNET_ROOT")
    ARGS+=(-v "$(dirname "$CUTENSORNET"):/sdk/cutensornet-root:ro"
           -e "LL_JETSON_CUTENSORNET_ROOT=/sdk/cutensornet-root/$(basename "$CUTENSORNET")")
fi
if [[ -n ${LL_DOCKER_NAME:-} ]]; then ARGS+=(--name "$LL_DOCKER_NAME"); fi
if [[ -n ${LL_DOCKER_CONFIG:-} ]]; then
    ARGS+=(-v "$(realpath "$LL_DOCKER_CONFIG"):/opt/looplibrarian/config.json:ro")
fi
if [[ -n ${LL_DOCKER_COMPILER_SCRIPTS:-} ]]; then
    ARGS+=(-v "$(realpath "$LL_DOCKER_COMPILER_SCRIPTS"):$COMPILER/scripts/correctness:ro")
fi
exec docker run "${ARGS[@]}" "$IMAGE" python3 compilation_cost/reproduce.py "$@"

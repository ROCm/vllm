#!/bin/bash
# Build the gfx1250-strict (MI450 A0) base and vLLM images.
# Run from the repo root. Override any variable from the environment, e.g.
#   ROCM_SDK_VERSION=10.3.0a20261106 TAG_SUFFIX=-test docker/build_rocm_gfx1250_strict.sh
set -euo pipefail

ROCM_SDK_VERSION=${ROCM_SDK_VERSION:-10.3.0a20261106}
ARCH=${ARCH:-gfx1250-strict}
# aiter jpvillam/gfx1250-strict-main: aiter main + strict kernel fixes and config tables.
AITER_BRANCH=${AITER_BRANCH:-ac34911df}
# The validated strict stack (ROCm torch, aiter, FlyDSL wheels) is cp312.
PYTHON_VERSION=${PYTHON_VERSION:-3.12}
TAG_SUFFIX=${TAG_SUFFIX:-}
BASE_IMAGE=${BASE_IMAGE:-vllm_${ARCH}_base:${ROCM_SDK_VERSION}${TAG_SUFFIX}}
FINAL_IMAGE=${FINAL_IMAGE:-vllm_${ARCH}:${ROCM_SDK_VERSION}${TAG_SUFFIX}}

DOCKER_BUILDKIT=1 docker build --progress=plain \
  -f docker/Dockerfile.rocm_base_gfx1250 \
  --build-arg ROCM_SDK_VERSION="$ROCM_SDK_VERSION" \
  --build-arg PYTORCH_ROCM_ARCH="$ARCH" \
  --build-arg AITER_BRANCH="$AITER_BRANCH" \
  --build-arg PYTHON_VERSION="$PYTHON_VERSION" \
  -t "$BASE_IMAGE" .

DOCKER_BUILDKIT=1 docker build --progress=plain \
  -f docker/Dockerfile.rocm_gfx1250 \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg ARG_PYTORCH_ROCM_ARCH="$ARCH" \
  -t "$FINAL_IMAGE" .

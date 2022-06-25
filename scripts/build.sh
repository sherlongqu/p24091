#!/usr/bin/env bash
# Configure, build and install edgevision under /opt/edgevision.
#
# Building on the Nano itself takes a few minutes; the script is meant to be run
# once after setup_jetson.sh and again after every deployment.
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly BUILD_DIR="${REPO_ROOT}/build"
readonly INSTALL_PREFIX="${INSTALL_PREFIX:-/opt/edgevision}"

log() { printf '[build] %s\n' "$*"; }

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DEDGEVISION_ENABLE_TENSORRT="${EDGEVISION_ENABLE_TENSORRT:-ON}" \
  -DEDGEVISION_ENABLE_ONNX="${EDGEVISION_ENABLE_ONNX:-ON}" \
  -DEDGEVISION_BUILD_TESTS=ON

cmake --build "${BUILD_DIR}" -j"$(nproc)"

log "running unit tests"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

log "installing to ${INSTALL_PREFIX}"
sudo mkdir -p "${INSTALL_PREFIX}/bin" "${INSTALL_PREFIX}/configs" "${INSTALL_PREFIX}/models"
sudo install -m 0755 "${BUILD_DIR}/src/app/edgevision" "${INSTALL_PREFIX}/bin/edgevision"
if [[ -x "${BUILD_DIR}/tools/engine_builder/engine_builder" ]]; then
  sudo install -m 0755 "${BUILD_DIR}/tools/engine_builder/engine_builder" \
    "${INSTALL_PREFIX}/bin/engine_builder"
fi
if [[ -x "${BUILD_DIR}/tools/detector_bench/detector_bench" ]]; then
  sudo install -m 0755 "${BUILD_DIR}/tools/detector_bench/detector_bench" \
    "${INSTALL_PREFIX}/bin/detector_bench"
fi
sudo cp -n "${REPO_ROOT}"/configs/*.yaml "${INSTALL_PREFIX}/configs/"
log "done"

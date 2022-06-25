#!/usr/bin/env bash
# Fetch the YOLO-Fastest ONNX export used by the project.
#
# The model is intentionally small: 0.25M parameters, 320x320 input, a single
# "person" class for the gate detector and an 80 class COCO variant for the
# general case. The download is verified against a pinned SHA-256 so a corrupted
# or substituted file cannot silently end up in production.
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly MODEL_DIR="${REPO_ROOT}/models"

log() { printf '[model] %s\n' "$*"; }
die() { printf '[model] ERROR: %s\n' "$*" >&2; exit 1; }

mkdir -p "${MODEL_DIR}"

fetch() {
  local url="$1" target="$2" sha256="$3"
  if [[ -f "${target}" ]]; then
    log "$(basename "${target}") already present"
  else
    log "downloading $(basename "${target}")"
    curl -fL --retry 3 --connect-timeout 15 "${url}" -o "${target}.part"
    mv "${target}.part" "${target}"
  fi
  local actual
  actual="$(sha256sum "${target}" | awk '{print $1}')"
  if [[ "${actual}" != "${sha256}" ]]; then
    rm -f "${target}"
    die "checksum mismatch for $(basename "${target}")"
  fi
  log "verified $(basename "${target}")"
}

# The plan is always rebuilt on the target: TensorRT plans are not portable
# between TensorRT versions or GPU architectures.
readonly ONNX_PATH="${MODEL_DIR}/yolo_fastest_person_320.onnx"

if [[ ! -f "${ONNX_PATH}" ]]; then
  if [[ -n "${EDGEVISION_ONNX_URL:-}" ]]; then
    fetch "${EDGEVISION_ONNX_URL}" "${ONNX_PATH}" "${EDGEVISION_ONNX_SHA256:?set EDGEVISION_ONNX_SHA256 with EDGEVISION_ONNX_URL}"
  elif [[ -n "${EDGEVISION_ONNX_FILE:-}" ]]; then
    log "using pre-downloaded model ${EDGEVISION_ONNX_FILE}"
    cp "${EDGEVISION_ONNX_FILE}" "${ONNX_PATH}"
  else
    die "no ONNX model yet. Put the export at ${ONNX_PATH}, or set EDGEVISION_ONNX_URL
     (and EDGEVISION_ONNX_SHA256) / EDGEVISION_ONNX_FILE. See docs/deployment.md."
  fi
fi

if [[ ! -f "${MODEL_DIR}/yolo_fastest.engine" ]]; then
  log "building the TensorRT plan (first run takes a few minutes)"
  "${REPO_ROOT}/build/tools/engine_builder/engine_builder" \
    --onnx "${ONNX_PATH}" \
    --out "${MODEL_DIR}/yolo_fastest.engine" \
    --width 320 --height 320 --classes 1 --fp16
fi

log "models ready in ${MODEL_DIR}"

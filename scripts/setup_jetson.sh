#!/usr/bin/env bash
# Configure a fresh JetPack 4.6.x image for edgevision.
#
# The script is idempotent: it can be re-run after a failed step without
# duplicating environment entries or reinstalling yaml-cpp from scratch.
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly ENV_FILE="/etc/profile.d/edgevision.sh"
readonly YAML_VERSION="0.7.0"
readonly YAML_PREFIX="/usr/local"

log() { printf '[setup] %s\n' "$*"; }
die() { printf '[setup] ERROR: %s\n' "$*" >&2; exit 1; }

require_jetson() {
  if [[ ! -r /etc/nv_tegra_release ]]; then
    die "this script targets JetPack on a Jetson; no /etc/nv_tegra_release found"
  fi
  log "L4T release: $(head -n1 /etc/nv_tegra_release)"
}

install_packages() {
  log "installing build dependencies"
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config git curl ca-certificates \
    libopencv-dev python3-dev libprotobuf-dev protobuf-compiler \
    v4l-utils gstreamer1.0-tools gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav
}

install_yaml_cpp() {
  if pkg-config --exists yaml-cpp; then
    log "yaml-cpp already available: $(pkg-config --modversion yaml-cpp)"
    return
  fi
  if [[ -f "${YAML_PREFIX}/lib/libyaml-cpp.so" || -f "${YAML_PREFIX}/lib/libyaml-cpp.a" ]]; then
    log "yaml-cpp already built under ${YAML_PREFIX}"
    return
  fi

  log "building yaml-cpp ${YAML_VERSION}"
  local workdir
  workdir="$(mktemp -d)"
  curl -fsSL "https://github.com/jbeder/yaml-cpp/archive/refs/tags/${YAML_VERSION}.tar.gz" \
    -o "${workdir}/yaml-cpp.tar.gz"
  tar -xzf "${workdir}/yaml-cpp.tar.gz" -C "${workdir}"
  cmake -S "${workdir}/yaml-cpp-${YAML_VERSION}" -B "${workdir}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DYAML_CPP_BUILD_TESTS=OFF \
    -DYAML_CPP_BUILD_TOOLS=OFF \
    -DCMAKE_INSTALL_PREFIX="${YAML_PREFIX}"
  cmake --build "${workdir}/build" -j"$(nproc)"
  sudo cmake --install "${workdir}/build"
  sudo ldconfig
  rm -rf "${workdir}"
}

write_environment() {
  log "writing ${ENV_FILE}"
  sudo tee "${ENV_FILE}" >/dev/null <<'EOF'
# edgevision: CUDA, TensorRT and the locally installed yaml-cpp
export CUDA_HOME=/usr/local/cuda
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:/usr/local/lib:/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TENSORRT_ROOT="/usr/src/tensorrt"
export EDGEVISION_CONFIG="/opt/edgevision/configs/default.yaml"

# Keep the GPU at maximum clocks for the lifetime of the service; the helper
# unit does the privileged part, these variables are for manual runs.
export EDGEVISION_MAX_PERFORMANCE=1
EOF
  sudo chmod 0644 "${ENV_FILE}"
}

configure_video_group() {
  if id -nG "${USER}" | grep -qw video; then
    log "user ${USER} is already in the video group"
    return
  fi
  log "adding ${USER} to the video group (log out and back in to take effect)"
  sudo usermod -aG video "${USER}"
}

verify_stack() {
  log "verifying the stack"
  if [[ -x /usr/src/tensorrt/bin/trtexec ]]; then
    /usr/src/tensorrt/bin/trtexec --version 2>/dev/null | head -n2 || true
  fi
  if [[ -f /usr/include/aarch64-linux-gnu/NvInfer.h ]]; then
    log "TensorRT headers found"
  else
    die "TensorRT headers missing; flash the JetPack image with TensorRT selected"
  fi
  pkg-config --modversion opencv4 || die "OpenCV development files missing"
  log "OpenCV $(pkg-config --modversion opencv4)"
}

main() {
  require_jetson
  install_packages
  install_yaml_cpp
  write_environment
  configure_video_group
  verify_stack
  log "done. Run scripts/build.sh next, then scripts/fetch_model.sh"
}

main "$@"

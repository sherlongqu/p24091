#!/usr/bin/env bash
# Long running stability test.
#
# Runs the real service pipeline for a configurable duration while sampling
# tegrastats once per second, then produces a markdown report. A 48 hour run is
# the release gate; a 10 minute run is the smoke test used after each change.
#
# Usage:
#   scripts/run_stress_test.sh [--duration 48h] [--out reports]
#                              [--config configs/default.yaml] [--source csi://0]
#                              [--smoke]
set -euo pipefail

readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DURATION="48h"
OUT_DIR="${REPO_ROOT}/reports"
CONFIG="${REPO_ROOT}/configs/default.yaml"
SOURCE=""
SMOKE=0

usage() {
  sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --duration) DURATION="${2:?}"; shift 2 ;;
    --out) OUT_DIR="${2:?}"; shift 2 ;;
    --config) CONFIG="${2:?}"; shift 2 ;;
    --source) SOURCE="${2:?}"; shift 2 ;;
    --smoke) SMOKE=1; DURATION="10m"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "unknown option $1" >&2; usage; exit 2 ;;
  esac
done

log() { printf '[stress] %s\n' "$*"; }
die() { printf '[stress] ERROR: %s\n' "$*" >&2; exit 1; }

parse_duration() {
  local value="$1"
  case "${value}" in
    *h) echo $(( ${value%h} * 3600 )) ;;
    *m) echo $(( ${value%m} * 60 )) ;;
    *s) echo $(( ${value%s} )) ;;
    *) echo "${value}" ;;
  esac
}

command -v tegrastats >/dev/null 2>&1 || die "tegrastats not found (JetPack only)"
[[ -x "${REPO_ROOT}/build/src/app/edgevision" ]] || \
  die "build/src/app/edgevision missing; run scripts/build.sh first"
[[ -f "${CONFIG}" ]] || die "configuration ${CONFIG} not found"

readonly SECONDS_TOTAL="$(parse_duration "${DURATION}")"
readonly STAMP="$(date +%Y%m%d-%H%M%S)"
readonly RUN_DIR="${OUT_DIR}/stress-${STAMP}"
mkdir -p "${RUN_DIR}"

readonly TEGRA_LOG="${RUN_DIR}/tegrastats.log"
readonly APP_LOG="${RUN_DIR}/edgevision.log"
readonly METRICS_CSV="${RUN_DIR}/metrics.csv"
readonly REPORT="${RUN_DIR}/report.md"

log "duration ${DURATION} (${SECONDS_TOTAL}s), output ${RUN_DIR}"

# The metrics CSV path is injected on the command line so two concurrent runs
# cannot overwrite each other's data.
APP_ARGS=(--config "${CONFIG}" --csv "${METRICS_CSV}" --seconds "${SECONDS_TOTAL}")
if [[ -n "${SOURCE}" ]]; then
  APP_ARGS+=(--source "${SOURCE}")
fi

cleanup() {
  local code=$?
  if [[ -n "${APP_PID:-}" ]] && kill -0 "${APP_PID}" 2>/dev/null; then
    kill -TERM "${APP_PID}" 2>/dev/null || true
    wait "${APP_PID}" 2>/dev/null || true
  fi
  if [[ -n "${TEGRA_PID:-}" ]] && kill -0 "${TEGRA_PID}" 2>/dev/null; then
    kill -TERM "${TEGRA_PID}" 2>/dev/null || true
    wait "${TEGRA_PID}" 2>/dev/null || true
  fi
  exit "${code}"
}
trap cleanup EXIT INT TERM

log "starting the pipeline"
"${REPO_ROOT}/build/src/app/edgevision" "${APP_ARGS[@]}" >"${APP_LOG}" 2>&1 &
APP_PID=$!

# Give the capture device and TensorRT a moment before sampling starts.
sleep 5
if ! kill -0 "${APP_PID}" 2>/dev/null; then
  die "pipeline exited during startup, see ${APP_LOG}"
fi

log "sampling tegrastats"
tegrastats --interval 1000 --logfile "${TEGRA_LOG}" &
TEGRA_PID=$!

START_EPOCH="$(date +%s)"
last_report=0
exit_code=0
while true; do
  now="$(date +%s)"
  elapsed=$((now - START_EPOCH))
  if (( elapsed >= SECONDS_TOTAL )); then
    break
  fi
  if ! kill -0 "${APP_PID}" 2>/dev/null; then
    log "pipeline exited after ${elapsed}s"
    wait "${APP_PID}" || exit_code=$?
    break
  fi
  if (( elapsed - last_report >= 300 )); then
    log "still running: ${elapsed}s / ${SECONDS_TOTAL}s"
    last_report=${elapsed}
  fi
  sleep 10
done

# Stop the sampler first so its last record lands before the report.
if kill -0 "${TEGRA_PID}" 2>/dev/null; then
  kill -TERM "${TEGRA_PID}" 2>/dev/null || true
  wait "${TEGRA_PID}" 2>/dev/null || true
fi
TEGRA_PID=""

if kill -0 "${APP_PID}" 2>/dev/null; then
  log "stopping the pipeline"
  kill -TERM "${APP_PID}" 2>/dev/null || true
  wait "${APP_PID}" || exit_code=$?
fi
APP_PID=""

log "analysing"
python3 "${SCRIPT_DIR}/analyze_stress_log.py" \
  --tegrastats "${TEGRA_LOG}" \
  --metrics "${METRICS_CSV}" \
  --app-log "${APP_LOG}" \
  --duration "${SECONDS_TOTAL}" \
  --output "${REPORT}" || true

log "report: ${REPORT}"
if (( exit_code != 0 )); then
  log "pipeline exited with status ${exit_code}"
  exit "${exit_code}"
fi

# The analyser writes the verdict into the report; echo it for the CI log.
grep -m1 "^- Verdict" "${REPORT}" || true

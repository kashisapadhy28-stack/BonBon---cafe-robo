#!/usr/bin/env bash
# Single-command launcher for the BonBon robot stack (with Hospital Dual-YOLO).
#
# Usage:
#   ./scripts/run_all.sh                 # Full stack (real HAL + Dual-YOLO)
#   ./scripts/run_all.sh --sim           # Simulation/mock HAL + Dual-YOLO + sim LLM
#   ./scripts/run_all.sh --vision        # Hospital Dual-YOLO vision node only
#   ./scripts/run_all.sh --no-nav        # Full stack without Nav2
#   ./scripts/run_all.sh --test          # Run verification suites
#   ./scripts/run_all.sh [extra ros2 launch args...]

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO_NAME="${ROS_DISTRO:-jazzy}"
WS_DIR="$ROOT_DIR/ros2_ws"

MODE="full"
SIMULATION="false"
ENABLE_NAV="true"
DETECTOR_BACKEND="dual_yolo"
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --sim)
      SIMULATION="true"
      ;;
    --vision)
      MODE="vision"
      ;;
    --no-nav)
      ENABLE_NAV="false"
      ;;
    --mock)
      DETECTOR_BACKEND="mock"
      ;;
    --test)
      MODE="test"
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

if [[ "$MODE" == "test" ]]; then
  bash "$ROOT_DIR/scripts/test.sh" --no-ros2
  bash "$ROOT_DIR/scripts/simulation_smoke_test.sh"
  set +u
  source "/opt/ros/${ROS_DISTRO_NAME}/setup.bash"
  source "$WS_DIR/install/setup.bash"
  set -u
  python3 -m pytest "$WS_DIR/src/bonbon_bringup/tests" -q
  python3 -m pytest "$WS_DIR/src/bonbon_vision/tests/test_detector.py" "$WS_DIR/src/bonbon_vision/tests/test_vision_node.py" -q
  exit 0
fi

if [[ ! -f "/opt/ros/${ROS_DISTRO_NAME}/setup.bash" ]]; then
  echo "ERROR: /opt/ros/${ROS_DISTRO_NAME}/setup.bash not found" >&2
  exit 1
fi

set +u
source "/opt/ros/${ROS_DISTRO_NAME}/setup.bash"
if [[ ! -f "$WS_DIR/install/setup.bash" ]]; then
  echo "[run_all] Building ROS2 workspace first..."
  (cd "$WS_DIR" && colcon build --symlink-install)
fi
source "$WS_DIR/install/setup.bash"
set -u

if [[ "$MODE" == "vision" ]]; then
  echo "[run_all] Launching Hospital Dual-YOLO Vision Node..."
  exec ros2 launch bonbon_vision hospital_vision.launch.py \
    "detector_backend:=${DETECTOR_BACKEND}" \
    "${EXTRA_ARGS[@]}"
fi

if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  OLLAMA_BIN="$(command -v ollama 2>/dev/null || echo "/home/arc/ollama_dist/bin/ollama")"
  if [[ -x "$OLLAMA_BIN" ]]; then
    echo "[run_all] Starting Ollama server ($OLLAMA_BIN)..."
    nohup "$OLLAMA_BIN" serve >/tmp/bonbon_ollama.log 2>&1 &
    for _ in {1..10}; do
      curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
      sleep 0.5
    done
  fi
fi

if [[ -z "${BONBON_JWT_SECRET:-}" ]]; then
  export BONBON_JWT_SECRET
  BONBON_JWT_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
fi

if [[ "$ENABLE_NAV" == "true" ]] && ! ros2 pkg prefix nav2_map_server >/dev/null 2>&1; then
  echo "[run_all] nav2_map_server not installed — launching with enable_navigation:=false"
  ENABLE_NAV="false"
fi

echo "[run_all] Launching full BonBon stack (simulation=${SIMULATION}, detector_backend=${DETECTOR_BACKEND}, enable_navigation=${ENABLE_NAV})..."
exec ros2 launch bonbon_bringup bringup.launch.py \
  "simulation:=${SIMULATION}" \
  "enable_navigation:=${ENABLE_NAV}" \
  "detector_backend:=${DETECTOR_BACKEND}" \
  "${EXTRA_ARGS[@]}"

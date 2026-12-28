#!/usr/bin/env bash
# =============================================================================
# One-Step VNAV CARLA Runner
# =============================================================================
# Usage on the CARLA machine:
#   bash run.sh                  # Starts CARLA (if needed) + records quad view
#   bash run.sh --serve          # Same + hosts output on http://localhost:8080
#   bash run.sh --duration 30    # Record for 30 seconds
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

for arg in "$@"; do
    if [ "$arg" == "--serve" ] || [ "$arg" == "--live" ]; then
        PY_ARGS+=("--live")
    else
        PY_ARGS+=("$arg")
    fi
done

echo "===================================================================="
echo "  VNAV One-Step CARLA Surveillance & Stereo Agent Runner"
echo "===================================================================="

# -----------------------------------------------------------------------------
# Step 1: Check if CARLA Server is running on port 2000; start it if not
# -----------------------------------------------------------------------------
is_carla_running() {
    ss -tln 2>/dev/null | grep -q ':2000 ' || netstat -tln 2>/dev/null | grep -q ':2000 '
}

if is_carla_running; then
    echo "[1/3] CARLA server is already running."
else
    echo "[1/3] CARLA is not running. Searching for CarlaUE4.sh ..."
    CARLA_SCRIPT=""
    for candidate in \
        "${CARLA_ROOT}/CarlaUE4.sh" \
        "/opt/carla-simulator/CarlaUE4.sh" \
        "/opt/carla/CarlaUE4.sh" \
        "$HOME/carla/CarlaUE4.sh" \
        "$HOME"/carla*/CarlaUE4.sh \
        "$HOME"/CARLA*/CarlaUE4.sh \
        /home/*/carla*/CarlaUE4.sh \
        /home/*/CARLA*/CarlaUE4.sh; do
        if [ -f "$candidate" ]; then
            CARLA_SCRIPT="$candidate"
            break
        fi
    done

    if [ -z "$CARLA_SCRIPT" ]; then
        CARLA_SCRIPT="$(find / -name "CarlaUE4.sh" 2>/dev/null | head -n 1 || true)"
    fi

    if [ -z "$CARLA_SCRIPT" ]; then
        echo "[ERROR] Could not find CarlaUE4.sh automatically."
        echo "        Please start CARLA manually or set: export CARLA_ROOT=/path/to/carla"
        exit 1
    fi

    export CARLA_ROOT="$(dirname "$CARLA_SCRIPT")"
    echo "      Found CARLA at: $CARLA_SCRIPT"
    echo "      Starting CARLA headless (-RenderOffScreen -nosound) in background ..."
    mkdir -p "$SCRIPT_DIR/output"
    nohup bash "$CARLA_SCRIPT" -RenderOffScreen -nosound > "$SCRIPT_DIR/output/carla_server.log" 2>&1 &

    echo -n "      Waiting for CARLA RPC server on port 2000 "
    for i in $(seq 1 60); do
        if ss -tln 2>/dev/null | grep -q ':2000 '; then
            echo " READY!"
            sleep 3
            break
        fi
        echo -n "."
        sleep 2
    done
fi

# -----------------------------------------------------------------------------
# Step 2: Select Python interpreter (prefer local venv with carla==0.9.15)
# -----------------------------------------------------------------------------
echo "[2/3] Checking Python environment ..."
# Remove any conflicting 0.9.16 user-level carla install if present
python3 -m pip uninstall -y carla >/dev/null 2>&1 || true

if [ -x "$SCRIPT_DIR/venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/venv/bin/python"
    echo "      Using existing virtualenv: $PYTHON_BIN"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
    echo "      Using existing virtualenv: $PYTHON_BIN"
else
    PYTHON_BIN="python3"
    echo "      Using system Python: $PYTHON_BIN"
fi

"$PYTHON_BIN" -c "import numpy, cv2, torch, ultralytics, timm" >/dev/null 2>&1 || {
    echo "      Installing numpy, opencv, torch, ultralytics (YOLO11n), and timm (DINOv2) ..."
    "$PYTHON_BIN" -m pip install --quiet "numpy<2" opencv-python-headless torch torchvision ultralytics timm pillow
}

"$PYTHON_BIN" -c "import carla" >/dev/null 2>&1 || {
    echo "      Installing carla==0.9.15 Python client library ..."
    "$PYTHON_BIN" -m pip install --quiet "carla==0.9.15"
}

# -----------------------------------------------------------------------------
# Step 3: Run the Surveillance & Stereo Agent Viewer
# -----------------------------------------------------------------------------
echo "[3/3] Running surveillance_view.py ..."
"$PYTHON_BIN" "$SCRIPT_DIR/surveillance_view.py" "${PY_ARGS[@]}"

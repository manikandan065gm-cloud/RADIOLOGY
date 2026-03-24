#!/bin/bash
# entrypoint.sh — Start backend (FastAPI) and frontend (Gradio) together

set -e

echo "============================================="
echo "  Radiology AI Report Generation System"
echo "  Version: 1.0.0"
echo "============================================="

# Start FastAPI backend in background
echo "[1/2] Starting FastAPI backend on port 8000..."
uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --log-level info &

BACKEND_PID=$!

# Wait for backend to be ready
echo "Waiting for backend to initialise..."
for i in {1..30}; do
    if curl -sf http://localhost:8000/api/health > /dev/null 2>&1; then
        echo "✓ Backend is ready."
        break
    fi
    sleep 2
done

# Start Gradio frontend
echo "[2/2] Starting Gradio frontend on port 7860..."
python frontend/ui.py &

FRONTEND_PID=$!

echo "============================================="
echo "  Backend  → http://localhost:8000"
echo "  Frontend → http://localhost:7860"
echo "  API Docs → http://localhost:8000/docs"
echo "============================================="

# Wait for either process to exit
wait -n $BACKEND_PID $FRONTEND_PID
EXIT_CODE=$?

echo "A process exited with code $EXIT_CODE. Shutting down."
kill $BACKEND_PID $FRONTEND_PID 2>/dev/null || true
exit $EXIT_CODE

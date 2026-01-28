#!/bin/bash

# Start Streamlit app and ngrok tunnel
# Usage: ./start.sh [port]
# Example: ./start.sh 8502

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Configuration - use first argument or default to 8501
STREAMLIT_PORT=${1:-8501}

echo "Starting Visual History Image Search..."

# Start Streamlit in the background
echo "Starting Streamlit app on port $STREAMLIT_PORT..."
streamlit run streamlit_app_with_clustering.py --server.port "$STREAMLIT_PORT" --server.address 0.0.0.0 &
STREAMLIT_PID=$!

# Give Streamlit a moment to start
sleep 3

# Start ngrok tunnel
echo "Starting ngrok tunnel to documerica.ngrok.app..."
ngrok http --url=documerica.ngrok.app "$STREAMLIT_PORT" &
NGROK_PID=$!

echo ""
echo "Services started:"
echo "  - Streamlit PID: $STREAMLIT_PID (http://localhost:$STREAMLIT_PORT)"
echo "  - ngrok PID: $NGROK_PID (https://documerica.ngrok.app)"
echo ""
echo "Press Ctrl+C to stop all services"

# Trap to clean up on exit
cleanup() {
    echo ""
    echo "Shutting down..."
    kill $STREAMLIT_PID 2>/dev/null || true
    kill $NGROK_PID 2>/dev/null || true
    echo "Done."
    exit 0
}

trap cleanup SIGINT SIGTERM

# Wait for both processes
wait

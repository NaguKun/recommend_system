#!/bin/bash

echo "========================================"
echo "EduRecommender - Starting Server"
echo "========================================"

cd backend

echo ""
echo "Checking Python environment..."
python3 --version

echo ""
echo "Starting FastAPI server..."
echo "Server will be available at: http://localhost:8000"
echo ""

python3 -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

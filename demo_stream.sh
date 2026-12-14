#!/usr/bin/env bash
set -eu
# Loopback capture; use a prerecorded real source paced as a live video stream.
# Alternate use: python experiment.py demo --source 0
P="${PYTHON:-.venv/bin/python}"
port="${DEMO_PORT:-41343}"
FF_LOG=outputs/demo-stream.log
ffmpeg -hide_banner -nostdin -loglevel warning -re -i raw/stream-demo.avi -an -c:v mpeg2video -f mpegts -listen 1 "http://127.0.0.1:${port}/" > "$FF_LOG" 2>&1 &
sender=$!
trap 'kill "$sender" 2>/dev/null || true' EXIT
sleep 1
"$P" experiment.py demo --source "http://127.0.0.1:${port}/" --seconds 18 | tee outputs/demo-output.log
ffmpeg -hide_banner -loglevel error -y -i outputs/realtime-demo.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart outputs/YOLOv8n-Live-Stream-Demo.mp4
ffprobe -v error -show_entries format=duration -of csv=p=0 outputs/YOLOv8n-Live-Stream-Demo.mp4

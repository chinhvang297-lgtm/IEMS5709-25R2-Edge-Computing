#!/bin/bash
# Test script for the faster-whisper ASR API container

echo "=== Health Check ==="
curl -s http://localhost:5092/health | python3 -m json.tool

echo ""
echo "=== Model List ==="
curl -s http://localhost:5092/v1/models | python3 -m json.tool

echo ""
echo "=== Transcription Test ==="
curl -s -X POST http://localhost:5092/v1/audio/transcriptions \
  -F "file=@asr_audio.wav" \
  -F "model=faster-whisper" | python3 -m json.tool

echo ""
echo "=== Save result to asr_result.txt ==="
curl -s -X POST http://localhost:5092/v1/audio/transcriptions \
  -F "file=@asr_audio.wav" \
  -F "model=faster-whisper" | python3 -c "import sys,json; print(json.load(sys.stdin)['text'])" > asr_result.txt
cat asr_result.txt
echo ""
echo "Done! Result saved to asr_result.txt"

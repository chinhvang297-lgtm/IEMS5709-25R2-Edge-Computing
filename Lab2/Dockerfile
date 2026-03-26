FROM dustynv/faster-whisper:r36.4.0-cu128-24.04

# Install FastAPI and uvicorn
RUN uv pip install fastapi uvicorn python-multipart

# Set up workspace
WORKDIR /workspace

# Copy the API script
COPY faster-whisper/api.py /workspace/api.py

# Pre-download the model during build to speed up startup
RUN python3 -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8')" || true

# Expose the service port
EXPOSE 5092

# Start the FastAPI server
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "5092"]

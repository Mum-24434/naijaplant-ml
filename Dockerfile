FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
# Install lightweight version by default (TFLite only)
RUN pip install --no-cache-dir \
    fastapi==0.111.0 \
    uvicorn[standard]==0.30.1 \
    python-multipart==0.0.9 \
    Pillow==10.3.0 \
    numpy==1.26.4

# Try to install tflite-runtime first; fall back to full TF
RUN pip install tflite-runtime || pip install tensorflow

COPY inference.py .

RUN mkdir -p /app/models/active /app/models/archive

EXPOSE 8000

CMD ["uvicorn", "inference:app", "--host", "0.0.0.0", "--port", "8000"]

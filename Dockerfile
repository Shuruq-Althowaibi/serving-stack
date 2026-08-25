FROM python:3.11-slim

# a non-root user whose home holds the model cache
RUN useradd --create-home app
ENV HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# requirements layer FIRST (cached across code edits)
COPY app/requirements.txt .
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
      -r requirements.txt

# code SECOND: layer that changes frequently
COPY app/ .
USER app

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

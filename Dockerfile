FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade pip && \
    pip install \
    --no-cache-dir \
    --retries 10 \
    --timeout 120 \
    --index-url https://pypi.org/simple \
    -r /tmp/requirements.txt

COPY . /app

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["uvicorn", "weather.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY frontend/requirements.txt /app/frontend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/frontend/requirements.txt

COPY frontend /app/frontend

EXPOSE 8502

CMD ["streamlit", "run", "frontend/app.py", "--server.port", "8502", "--server.address", "0.0.0.0"]

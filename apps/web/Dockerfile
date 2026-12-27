FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-web.txt
COPY src ./src
COPY apps/web ./apps/web
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
EXPOSE 8000
CMD ["sh","-c","uvicorn apps.web.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]

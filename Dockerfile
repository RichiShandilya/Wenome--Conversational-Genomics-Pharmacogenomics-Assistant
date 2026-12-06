# Backend container (FastAPI + RAG). Build: docker build -t wenome-api .
FROM python:3.11-slim
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend backend
COPY src src
COPY data data
COPY sample_vcf sample_vcf
ENV RETRIEVER=tfidf PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]

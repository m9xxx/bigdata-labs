FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY config.py hospital_data.py /app/
COPY pipeline /app/pipeline
COPY model_server /app/model_server
COPY artifacts /app/artifacts
ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "model_server.model:app", "--host", "0.0.0.0", "--port", "8000"]

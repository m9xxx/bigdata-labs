FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY config.py hospital_data.py /app/
COPY pipeline /app/pipeline
COPY load_generator /app/load_generator
COPY scripts /app/scripts
ENV PYTHONPATH=/app
CMD ["python", "load_generator/generator.py"]

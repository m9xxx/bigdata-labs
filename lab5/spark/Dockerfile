FROM apache/spark:3.5.1-python3
USER root
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY config.py hospital_data.py /app/
COPY pipeline /app/pipeline
COPY spark /app/spark
COPY artifacts /app/artifacts
ENV PYTHONPATH=/app
ENV SPARK_NO_DAEMONIZE=true
CMD ["/opt/spark/bin/spark-submit", "--master", "spark://spark-master:7077", \
     "--packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1", \
     "/app/spark/stream_predict.py"]

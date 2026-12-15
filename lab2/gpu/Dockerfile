# Образ для трека B лабораторной 2: cuDF plugin for Apache Spark
# (раньше назывался RAPIDS Accelerator for Apache Spark).
#
# Официальные требования и версии:
#   https://nvidia.github.io/cudf-spark/docs/download.html
# Плагин v26.10.0, сборка под CUDA 12.9, Spark 3.5.x, Scala 2.12.
# Собирать и запускать ТОЛЬКО на машине с NVIDIA GPU и драйвером R525+.
# На macOS и на CPU-only машине этот образ не имеет смысла.
#
# Студенту с RTX 5060 Ti 16 ГБ: GPU семейства Blackwell плагином заявлен как
# поддерживаемый. Нужны актуальный драйвер NVIDIA, Docker Desktop + WSL2
# и NVIDIA Container Toolkit (чтобы работал флаг --gpus all).

FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04

ARG SPARK_VERSION=3.5.6
ARG RAPIDS_VERSION=26.10.0

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    SPARK_HOME=/opt/spark \
    PATH=/opt/spark/bin:/usr/lib/jvm/java-17-openjdk-amd64/bin:${PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-17-jre-headless \
        python3 \
        python3-pip \
        wget \
        ca-certificates \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && pip3 install --no-cache-dir pandas pyarrow \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q "https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop3.tgz" \
    && tar -xzf "spark-${SPARK_VERSION}-bin-hadoop3.tgz" -C /opt \
    && mv "/opt/spark-${SPARK_VERSION}-bin-hadoop3" /opt/spark \
    && rm "spark-${SPARK_VERSION}-bin-hadoop3.tgz"

RUN mkdir -p /opt/sparkRapidsPlugin \
    && wget -q "https://repo1.maven.org/maven2/com/nvidia/rapids-4-spark_2.12/${RAPIDS_VERSION}/rapids-4-spark_2.12-${RAPIDS_VERSION}.jar" \
         -O "/opt/sparkRapidsPlugin/rapids-4-spark_2.12-${RAPIDS_VERSION}.jar" \
    && wget -q "https://raw.githubusercontent.com/apache/spark/v${SPARK_VERSION}/examples/src/main/scripts/getGpusResources.sh" \
         -O /opt/sparkRapidsPlugin/getGpusResources.sh \
    && chmod +x /opt/sparkRapidsPlugin/getGpusResources.sh

WORKDIR /workspace
CMD ["bash"]

FROM apache/spark:3.5.1

USER root

# Minimal utilities for fetching jars
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*

# Iceberg + S3A (Hadoop AWS) jars expected by existing DAGs
#
# Pin versions to match DAG configs:
# - Iceberg Spark runtime 3.5 / Scala 2.12
# - Hadoop AWS 3.3.4
# - AWS Java SDK bundle 1.12.262
ARG ICEBERG_VERSION=1.4.2
ARG HADOOP_AWS_VERSION=3.3.4
ARG AWS_BUNDLE_VERSION=1.12.262

RUN set -eux; \
  mkdir -p /opt/spark/jars; \
  curl -fsSL -o /opt/spark/jars/iceberg-spark-runtime-3.5_2.12-${ICEBERG_VERSION}.jar \
    https://repo1.maven.org/maven2/org/apache/iceberg/iceberg-spark-runtime-3.5_2.12/${ICEBERG_VERSION}/iceberg-spark-runtime-3.5_2.12-${ICEBERG_VERSION}.jar; \
  curl -fsSL -o /opt/spark/jars/hadoop-aws-${HADOOP_AWS_VERSION}.jar \
    https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/${HADOOP_AWS_VERSION}/hadoop-aws-${HADOOP_AWS_VERSION}.jar; \
  curl -fsSL -o /opt/spark/jars/aws-java-sdk-bundle-${AWS_BUNDLE_VERSION}.jar \
    https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/${AWS_BUNDLE_VERSION}/aws-java-sdk-bundle-${AWS_BUNDLE_VERSION}.jar

# Default Spark configs (Iceberg catalog + MinIO S3A endpoint) can be overridden per spark-submit conf.
COPY spark-defaults.conf /opt/spark/conf/spark-defaults.conf

USER 185


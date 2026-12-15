#!/bin/bash
# Поднимает kind-кластер и ставит операторы. Нужен Docker на машине студента.
set -euo pipefail
CLUSTER="${CLUSTER_NAME:-lab6}"
if ! command -v kind >/dev/null; then
  echo "установите kind: https://kind.sigs.k8s.io/docs/user/quick-start/"
  exit 1
fi
if ! kind get clusters | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER"
fi
kubectl cluster-info
kubectl apply -f kubernetes/manifests/namespace.yaml
# операторы (нужен helm и сеть)
if command -v helm >/dev/null; then
  helm repo add spark-operator https://kubeflow.github.io/spark-operator || true
  helm repo update
  helm upgrade --install spark-operator spark-operator/spark-operator -n spark-operator --create-namespace --wait || true
fi
kubectl apply -f kubernetes/manifests/
echo "кластер $CLUSTER готов. Spark UI/оператор смотрите через kubectl port-forward"

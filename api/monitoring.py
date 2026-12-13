
from prometheus_client import Counter, Histogram, Gauge

# Total prediction requests
PREDICTION_REQUESTS = Counter(
    "model_prediction_requests_total",
    "Total model prediction requests"
)

# Prediction classes
PREDICTION_RESULTS = Counter(
    "model_prediction_results_total",
    "Total predictions by class",
    ["prediction"]
)

# Prediction processing time
PREDICTION_LATENCY = Histogram(
    "model_prediction_latency_seconds",
    "Time taken for model predictions"
)

# Current model availability
MODEL_STATUS = Gauge(
    "model_status",
    "Model availability: 1=available, 0=unavailable"
)

MODEL_STATUS.set(1)

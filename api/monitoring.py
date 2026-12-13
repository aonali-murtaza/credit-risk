
from prometheus_client import Counter, Histogram, Gauge

# Total prediction requests
PREDICTION_REQUESTS = Counter(
    "model_prediction_requests_total",
    "Total number of prediction requests"
)

# Predictions by class
PREDICTION_RESULTS = Counter(
    "model_prediction_results_total",
    "Total predictions by predicted class",
    ["prediction"]
)

# Prediction processing time
PREDICTION_LATENCY = Histogram(
    "model_prediction_latency_seconds",
    "Time taken to generate predictions",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)
)

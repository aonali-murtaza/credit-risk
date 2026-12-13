from fastapi import FastAPI
from api.routes import router
from prometheus_client import make_asgi_app


app = FastAPI(
    title="Credit Risk Prediction API",
    description="ML-based credit risk prediction",
    version="1.0.0"
)

app.include_router(router)

# Prometheus metrics endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


@app.get("/")
def home():
    return {
        "message": "Credit Risk Prediction API is running"
    }
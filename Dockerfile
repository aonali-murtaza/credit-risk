FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/

COPY src/ ./src/

COPY models/ ./models/

COPY . .

EXPOSE 5000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port 8000 & python frontend/app.py"]






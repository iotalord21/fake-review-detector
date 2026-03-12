# ── Fake Review Detector — Docker Image ──────────────────────
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Train model at build time (so image is ready to serve)
RUN python train_model.py

# Expose Flask port
EXPOSE 5000

# Environment
ENV FLASK_ENV=production
ENV PYTHONPATH=/app

# Run the app
CMD ["python", "app/app.py"]

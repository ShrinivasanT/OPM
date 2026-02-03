# Dockerfile to run the OPM training pipeline (train_pipeline.py)
# Uses TensorFlow official image (CPU). Mount your local data directory to /app/data.
FROM tensorflow/tensorflow:2.12.0

# Set working directory
WORKDIR /app

# Install system dependencies required by rasterio and other libs
RUN apt-get update && apt-get install -y --no-install-recommends build-essential gdal-bin libgdal-dev && rm -rf /var/lib/apt/lists/*

# Copy only requirements first to leverage Docker cache
COPY requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy project files
COPY . /app

# Create models directory (can be overridden by mounting a volume)
RUN mkdir -p /app/models

# Default environment variables (can be overridden at runtime)
ENV PYTHONUNBUFFERED=1
ENV DATA_DIR=/app/data

# By default run the training pipeline for plastic_debris.
# You can override CMD or pass additional CLI args to `docker run`.
ENTRYPOINT ["python", "train_pipeline.py"]
CMD ["--pollutants", "plastic_debris"]


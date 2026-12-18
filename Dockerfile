FROM python:3.12-slim

# LightGBM / XGBoost need the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt streamlit==1.67.0

COPY pyproject.toml README.md ./
COPY tsengine ./tsengine
COPY configs ./configs
COPY app ./app
COPY data/raw/*.csv data/raw/*.json ./data/raw/
RUN pip install --no-cache-dir --no-deps .

ENV MPLBACKEND=Agg TSENGINE_DATA_DIR=/app/data
EXPOSE 8501
# default: the interactive dashboard; override e.g. `docker run tsengine tsengine run configs/nyc_taxi.yaml`
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]

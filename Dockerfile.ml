FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt
COPY quantintel ./quantintel
RUN useradd --create-home quantintel && mkdir /app/artifacts && chown quantintel:quantintel /app/artifacts
USER quantintel
ENTRYPOINT ["python", "-m", "quantintel.ftt"]

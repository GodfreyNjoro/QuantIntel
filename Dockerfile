FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY quantintel ./quantintel
RUN useradd --create-home quantintel
USER quantintel
ENTRYPOINT ["python", "-m", "quantintel.collect"]

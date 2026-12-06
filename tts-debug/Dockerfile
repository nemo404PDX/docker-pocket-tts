FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY proxy.py .
RUN useradd --create-home --uid 10001 debugtts && mkdir /model-cache && chown debugtts /model-cache
USER debugtts
ENV PYTHONUNBUFFERED=1 HF_HOME=/model-cache
CMD ["waitress-serve", "--listen=0.0.0.0:49113", "proxy:app"]


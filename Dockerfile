FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8000
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY agent.py .
# Agent Manager runs agents as a non-root user only.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin agent
USER 10001
EXPOSE 8000
# With Agent Manager's tracing settings present, run under its instrumentation wrapper.
CMD ["sh", "-c", "if [ -n \"$AMP_OTEL_ENDPOINT\" ]; then exec amp-instrument python agent.py; else exec python agent.py; fi"]

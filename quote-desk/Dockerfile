# AgentCore Runtime contract: POST /invocations + GET /ping on port 8080, ARM64 image
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY agent.py .
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin agent
USER 10001
EXPOSE 8080
# Traces go to Agent Manager: AMP_OTEL_ENDPOINT and AMP_AGENT_API_KEY come from the runtime's environment
CMD ["amp-instrument", "python", "agent.py"]

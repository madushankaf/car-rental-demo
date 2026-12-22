"""Avis Quote Desk: the smallest agent there is, for the "onboard an agent from the terminal" demo step.
Agent Manager gives it a gateway LLM URL and key, and traces it through amp-instrument, wherever it runs:

  laptop:          amp-instrument python agent.py "Quote a 4-day SUV at JFK"
  AWS AgentCore:   the same image as a server (POST /invocations, GET /ping on :8080): amp-instrument python agent.py
"""
import os
import sys
import time

from openai import OpenAI

RATES = "Daily rates (USD): economy 49, midsize 62, SUV 89, premium 129, electric 95. Taxes and fees: 18%."

llm = OpenAI(base_url=os.environ["LLM_PROVIDER_URL"], api_key="gateway-managed",
             default_headers={os.getenv("LLM_KEY_HEADER", "api-key"): os.environ["LLM_PROVIDER_KEY"]})


def quote(question: str) -> str:
    answer = llm.chat.completions.create(model="gpt-4o-mini", temperature=0, messages=[
        {"role": "system", "content": f"You are the Avis Quote Desk. Quote rentals from these rates only. {RATES}"},
        {"role": "user", "content": question or "Quote a 4-day SUV rental at JFK"}])
    return answer.choices[0].message.content


if len(sys.argv) > 1:  # one question from the command line
    print(quote(" ".join(sys.argv[1:])))
else:  # AgentCore Runtime contract
    import uvicorn
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI()

    class Invocation(BaseModel):
        prompt: str = ""

    @app.post("/invocations")
    def invocations(body: Invocation):
        return {"response": quote(body.prompt)}

    @app.get("/ping")
    def ping():
        return {"status": "Healthy", "time_of_last_update": int(time.time())}

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))

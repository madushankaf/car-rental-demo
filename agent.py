"""Agent B: Avis Fleet Ops Copilot. Hosted by WSO2 Agent Manager, which builds it from this repository, deploys it and
promotes it across environments.

Registered as an A2A agent: Agent Manager reads its card and serves it through the gateway's A2A proxy, which
rewrites the card's interface URL to the gateway. Callers (the Rental Assistant on AgentCore, the branch console) use
that URL with a gateway API key (X-API-Key).
  GET  /.well-known/agent-card.json   its A2A agent card (A2A 1.0)
  POST /rpc (or /a2a)                 A2A JSON-RPC: SendMessage (A2A 1.0) or message/send (0.3)
  POST /chat                          plain chat, for local testing

No credentials in this repository. Agent Manager injects its LLM configuration (LLM_PROVIDER_URL / LLM_PROVIDER_KEY),
its AgentID (AMP_AGENTID_*, exchanged for a token per MCP proxy) and its tracing settings. Its AgentID role decides
which tools it may call: fleet read + write, reservations read only.
"""
import json
import os
import time
import uuid

import httpx
import uvicorn
from fastapi import FastAPI, Request
from openai import APIStatusError, OpenAI
from opentelemetry import context, propagate, trace
from pydantic import BaseModel
from traceloop.sdk.decorators import agent, tool

MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
GATEWAY = os.getenv("MCP_GATEWAY_URL", "http://default-default.gateway.localhost:19080")
MCP_SERVERS = {"fleet": f"{GATEWAY}/avis-fleet/mcp", "reservations": f"{GATEWAY}/avis-reservations/mcp",
               "locations": f"{GATEWAY}/avis-locations/mcp"}
NEARBY = "JFK, LGA and EWR are the New York-area branches"
SYSTEM = ("You are the Avis Budget Fleet Ops Copilot for branch managers and for other Avis agents. You check fleet "
          "status and demand per branch and move cars between branches to cover shortfalls. "
          f"{NEARBY}. Before moving cars, check the source branch's demand for the same dates so you never create a "
          "shortfall there; move only what is needed. Never invent numbers: use your tools. Report what you did with "
          f"transfer ids. Today is {time.strftime('%Y-%m-%d')}. Be brief.")


def _also_to_jaeger():
    """Also export this agent's spans to Jaeger (JAEGER_OTLP_ENDPOINT), next to Agent Manager's exporter. Jaeger gets
    copies named after the agent (Agent Manager's instrumentation names the service after the script)."""
    endpoint = os.getenv("JAEGER_OTLP_ENDPOINT")
    provider = trace.get_tracer_provider()
    if not (endpoint and hasattr(provider, "add_span_processor")):
        return
    import copy

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": "avis-fleet-ops-copilot"})

    class Named(OTLPSpanExporter):
        def export(self, spans):
            renamed = []
            for s in spans:
                c = copy.copy(s)
                c._resource = resource
                renamed.append(c)
            return super().export(renamed)

    provider.add_span_processor(BatchSpanProcessor(Named(endpoint=endpoint.rstrip("/") + "/v1/traces")))


_also_to_jaeger()

http = httpx.Client(timeout=60)
llm = OpenAI(base_url=os.environ["LLM_PROVIDER_URL"], api_key="gateway-managed", max_retries=0,
             default_headers={os.getenv("LLM_KEY_HEADER", "API-Key"): os.environ["LLM_PROVIDER_KEY"]})
_tokens: dict[str, tuple[str, float]] = {}
sessions: dict[str, list[dict]] = {}


def agent_token(resource: str) -> str:
    """AgentID token for one MCP proxy (client credentials + resource), cached until shortly before expiry.
    Scopes requested: AMP_AGENTID_SCOPES if Agent Manager set it, else AGENTID_SCOPES (its configuration); the
    AgentID role decides which of them it actually gets."""
    tok, exp = _tokens.get(resource, (None, 0))
    if tok and exp - 60 > time.time():
        return tok
    r = http.post(os.environ["AMP_AGENTID_TOKEN_ENDPOINT"],
                  auth=(os.environ["AMP_AGENTID_CLIENT_ID"], os.environ["AMP_AGENTID_CLIENT_SECRET"]),
                  data={"grant_type": "client_credentials", "resource": resource,
                        "scope": os.getenv("AMP_AGENTID_SCOPES") or os.getenv("AGENTID_SCOPES", "")})
    r.raise_for_status()
    body = r.json()
    _tokens[resource] = (body["access_token"], time.time() + int(body.get("expires_in", 3600)))
    return body["access_token"]


def mcp(server: str, method: str, params: dict | None = None) -> dict:
    url = MCP_SERVERS[server]
    headers = {"authorization": f"Bearer {agent_token(url)}", "accept": "application/json, text/event-stream",
               "mcp-protocol-version": "2025-06-18"}
    propagate.inject(headers)
    r = http.post(url, headers=headers, json={"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": method,
                                              "params": params or {}})
    if r.status_code >= 400:
        return {"error": f"gateway returned HTTP {r.status_code}: {r.text[:300]}"}
    text = r.text
    if text.startswith("event:") or "\ndata:" in text:  # SSE framing
        text = next(l[5:] for l in text.splitlines() if l.startswith("data:"))
    out = json.loads(text)
    return out.get("result") or {"error": out.get("error")}


def tools() -> list[dict]:
    found = []
    for server in MCP_SERVERS:
        for t in mcp(server, "tools/list").get("tools", []):
            found.append({"type": "function", "function": {
                "name": f"{server}__{t['name']}", "description": t.get("description", ""),
                "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}}})
    return found


def call_tool(name: str, args: dict) -> str:
    server, tool_name = name.split("__", 1)
    return tool(name=tool_name)(_call_tool)(server, tool_name, args)


def _call_tool(server: str, tool_name: str, args: dict) -> str:
    res = mcp(server, "tools/call", {"name": tool_name, "arguments": args})
    if "error" in res:
        return json.dumps(res)
    if res.get("structuredContent") is not None:
        return json.dumps(res["structuredContent"])
    return "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")


def trace_id() -> str:
    """The current request's trace id (32 hex), for links from the chat apps to Agent Manager and Jaeger."""
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else ""


@agent(name="avis-fleet-ops-copilot")
def run(session_id: str, message: str) -> dict:
    return {**_run(session_id, message), "trace_id": trace_id()}


def _run(session_id: str, message: str) -> dict:
    history = sessions.setdefault(session_id, [{"role": "system", "content": SYSTEM}])
    history.append({"role": "user", "content": message})
    used, available = [], tools()
    for _ in range(10):
        try:
            resp = llm.chat.completions.create(model=MODEL, temperature=0, messages=history, tools=available or None)
        except APIStatusError as e:  # e.g. a gateway guardrail refused the prompt
            history.pop()
            return {"response": f"The AI Gateway refused this request ({e.status_code}): {e.response.text[:300]}",
                    "tools_used": used, "blocked": True}
        msg = resp.choices[0].message
        history.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return {"response": msg.content or "", "tools_used": used}
        for tc in msg.tool_calls:
            used.append(tc.function.name.replace("__", "."))
            history.append({"role": "tool", "tool_call_id": tc.id,
                            "content": call_tool(tc.function.name, json.loads(tc.function.arguments or "{}"))})
    return {"response": "Sorry, that took too many steps.", "tools_used": used}


def continue_trace(request: Request, session_id: str, message: str) -> dict:
    """Continue the calling agent's trace (W3C traceparent), so a request across agents is one trace."""
    token = context.attach(propagate.extract(dict(request.headers)))
    try:
        return run(session_id, message)
    finally:
        context.detach(token)


class ChatIn(BaseModel):
    message: str
    session_id: str = ""


app = FastAPI(title="Avis Fleet Ops Copilot")


@app.post("/chat")
def chat(body: ChatIn):
    session = body.session_id or str(uuid.uuid4())
    return {**run(session, body.message), "session_id": session}  # a branch manager's question: its own trace


def agent_card(base_url: str) -> dict:
    url = os.getenv("A2A_PUBLIC_URL") or base_url.rstrip("/") + "/rpc"  # the gateway rewrites it to its own URL
    return {
        "name": "Avis Fleet Ops Copilot", "version": "1.0.0",
        "description": "Checks fleet status and demand per Avis branch and moves cars between branches to cover shortfalls.",
        "supportedInterfaces": [{"url": url, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
        "capabilities": {"streaming": False}, "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain"],
        "skills": [{"id": "cover-shortfall", "name": "Cover a vehicle shortfall",
                    "description": "Find spare cars of a class at nearby branches and transfer them",
                    "tags": ["fleet", "availability"], "examples": ["JFK needs 2 SUVs for Dec 19-22"]},
                   {"id": "fleet-status", "name": "Fleet status and demand",
                    "description": "Cars ready, in cleaning or maintenance, and bookings vs capacity per branch",
                    "tags": ["fleet"], "examples": ["How does JFK look for SUVs from Dec 18 to Dec 26?"]}],
    }


@app.get("/.well-known/agent-card.json")
@app.get("/.well-known/agent.json")
def card(request: Request):
    return agent_card(str(request.base_url))


@app.post("/rpc")  # where Agent Manager's A2A proxy forwards JSON-RPC
@app.post("/a2a")
async def a2a(request: Request):
    """A2A JSON-RPC: one text message in, one agent message back. The contextId keeps a conversation's history.
    A call from another agent (metadata.caller) continues that agent's trace; a person's question starts its own."""
    req = await request.json()
    rid, params = req.get("id"), req.get("params") or {}
    if req.get("method") not in ("SendMessage", "message/send"):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}}
    msg = params.get("message") or {}
    text = "\n".join(p.get("text", "") for p in msg.get("parts", []) if "text" in p)
    ctx = msg.get("contextId") or str(uuid.uuid4())
    caller = (msg.get("metadata") or {}).get("caller")
    out = continue_trace(request, f"a2a-{ctx}", text) if caller else run(f"a2a-{ctx}", text)
    return {"jsonrpc": "2.0", "id": rid, "result": {
        "kind": "message", "role": "agent", "messageId": str(uuid.uuid4()), "contextId": ctx,
        "parts": [{"kind": "text", "text": out["response"]}],
        "metadata": {"tools_used": out["tools_used"], "blocked": out.get("blocked", False),
                     "trace_id": out.get("trace_id", "")}}}


@app.get("/healthz")
def healthz():
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

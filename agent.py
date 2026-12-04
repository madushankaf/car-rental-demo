"""Agent B: Avis Fleet Ops Copilot. Hosted by WSO2 Agent Manager, which builds it from this repository, deploys it and
promotes it across environments.

Two ways in, both through Agent Manager's gateway (X-API-Key):
  POST /chat                     branch managers' chat (Agent Manager chat-api: {"message", "session_id"} → {"response"})
  POST /a2a                      A2A JSON-RPC (message/send) from other agents, e.g. the Rental Assistant on AgentCore
  GET  /.well-known/agent-card.json   its A2A agent card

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
from opentelemetry import context, propagate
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

http = httpx.Client(timeout=60)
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


def complete(messages: list[dict], tool_defs: list[dict]) -> dict:
    r = http.post(os.environ["LLM_PROVIDER_URL"].rstrip("/") + "/chat/completions",
                  headers={os.getenv("LLM_KEY_HEADER", "API-Key"): os.environ["LLM_PROVIDER_KEY"]},
                  json={"model": MODEL, "temperature": 0, "messages": messages, "tools": tool_defs or None})
    if r.status_code != 200:  # e.g. a gateway guardrail refused the prompt
        return {"error": f"The AI Gateway refused this request (HTTP {r.status_code}): {r.text[:300]}"}
    return r.json()["choices"][0]["message"]


@agent(name="avis-fleet-ops-copilot")
def run(session_id: str, message: str) -> dict:
    history = sessions.setdefault(session_id, [{"role": "system", "content": SYSTEM}])
    history.append({"role": "user", "content": message})
    used, available = [], tools()
    for _ in range(10):
        msg = complete(history, available)
        if "error" in msg:
            history.pop()
            return {"response": msg["error"], "tools_used": used, "blocked": True}
        history.append({k: v for k, v in msg.items() if v is not None and k in ("role", "content", "tool_calls")})
        if not msg.get("tool_calls"):
            return {"response": msg.get("content") or "", "tools_used": used}
        for tc in msg["tool_calls"]:
            fn = tc["function"]
            used.append(fn["name"].replace("__", "."))
            history.append({"role": "tool", "tool_call_id": tc["id"],
                            "content": call_tool(fn["name"], json.loads(fn.get("arguments") or "{}"))})
    return {"response": "Sorry, that took too many steps.", "tools_used": used}


def traced(request: Request, session_id: str, message: str) -> dict:
    """Continue the caller's trace (W3C traceparent), so a request across agents is one trace."""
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
def chat(body: ChatIn, request: Request):
    session = body.session_id or str(uuid.uuid4())
    return {**traced(request, session, body.message), "session_id": session}


AGENT_CARD = {
    "protocolVersion": "0.3.0", "name": "Avis Fleet Ops Copilot", "version": "1.0.0",
    "description": "Checks fleet status and demand per Avis branch and moves cars between branches to cover shortfalls.",
    "url": os.getenv("A2A_PUBLIC_URL", "/a2a"), "preferredTransport": "JSONRPC",
    "capabilities": {"streaming": False}, "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain"],
    "securitySchemes": {"apiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}},
    "security": [{"apiKey": []}],
    "skills": [{"id": "cover-shortfall", "name": "Cover a vehicle shortfall",
                "description": "Find spare cars of a class at nearby branches and transfer them",
                "tags": ["fleet", "availability"], "examples": ["JFK needs 2 SUVs for Dec 19-22"]}],
}


@app.get("/.well-known/agent-card.json")
@app.get("/.well-known/agent.json")
def agent_card():
    return AGENT_CARD


@app.post("/a2a")
async def a2a(request: Request):
    """A2A JSON-RPC: message/send with text parts → one agent message back (each call is its own A2A context)."""
    req = await request.json()
    rid, params = req.get("id"), req.get("params") or {}
    if req.get("method") != "message/send":
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}}
    msg = params.get("message") or {}
    text = "\n".join(p.get("text", "") for p in msg.get("parts", []) if p.get("kind") == "text")
    ctx = msg.get("contextId") or str(uuid.uuid4())
    out = traced(request, f"a2a-{ctx}", text)
    return {"jsonrpc": "2.0", "id": rid, "result": {
        "kind": "message", "role": "agent", "messageId": str(uuid.uuid4()), "contextId": ctx,
        "parts": [{"kind": "text", "text": out["response"]}],
        "metadata": {"tools_used": out["tools_used"]}}}


@app.get("/healthz")
def healthz():
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

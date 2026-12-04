# Avis Fleet Ops Copilot

Fleet copilot for Avis Budget branch managers, and an A2A service for other Avis agents (for example the customer
Rental Assistant on Amazon Bedrock AgentCore). Built from this repository and run by **WSO2 Agent Manager** as a
platform-hosted agent.

| | |
|---|---|
| Chat | `POST /chat {"message": "...", "session_id": "..."}` → `{"response": "...", "tools_used": [...]}` (port 8000) |
| A2A | `POST /a2a` JSON-RPC `message/send` · agent card at `/.well-known/agent-card.json` |
| Tools | MCP through the AI Gateway: `avis-fleet` (status, demand, transfers), `avis-reservations` and `avis-locations` (read) |
| Model | its LLM configuration (through the AI Gateway) |

**No credentials live in this repository.** At deploy time Agent Manager injects its LLM URL and key
(`LLM_PROVIDER_URL`, `LLM_PROVIDER_KEY`), its AgentID (`AMP_AGENTID_*`), which the gateway checks against the agent's
role for every tool call, and its tracing settings. Callers' W3C `traceparent` is continued, so a request that starts
in another agent is one trace.

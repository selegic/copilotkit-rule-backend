"""
Salesforce MCP Copilot Backend using Google ADK.

FastAPI application that exposes an ADK agent with Salesforce MCP tools
via the AG-UI protocol for CopilotKit integration.
"""

import os
import secrets
import hashlib
import base64
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from starlette.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from ag_ui_adk import ADKAgent
from ag_ui.core import RunAgentInput

from agent import create_salesforce_adk_agent
from salesforce import exchange_token

load_dotenv()

# Create FastAPI app
app = FastAPI(title="Salesforce MCP Copilot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- PKCE Helper ---
def generate_pkce_challenge():
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = hashlib.sha256(code_verifier.encode('ascii')).digest()
    code_challenge = base64.urlsafe_b64encode(code_challenge).decode('ascii').rstrip('=')
    return code_verifier, code_challenge


# --- OAuth Routes ---
@app.get("/api/v1/auth/salesforce")
async def salesforce_auth():
    client_id = os.getenv("SALESFORCE_CLIENT_ID")
    redirect_uri = os.getenv("SALESFORCE_REDIRECT_URI", "http://localhost:8000/api/v1/auth/callback")
    login_url = os.getenv("SALESFORCE_LOGIN_URL", "https://login.salesforce.com")
    
    code_verifier, code_challenge = generate_pkce_challenge()
    
    # Required scopes
    scopes = "api sfap_api refresh_token offline_access einstein_gpt_api"
    
    auth_url = (
        f"{login_url}/services/oauth2/authorize"
        f"?response_type=code"
        f"&client_id={client_id}"
        f"&redirect_uri={redirect_uri}"
        f"&code_challenge={code_challenge}"
        f"&code_challenge_method=S256"
        f"&scope={scopes}"
    )
    
    response = RedirectResponse(auth_url)
    response.set_cookie(key="pkce_verifier", value=code_verifier, httponly=True, max_age=600)
    return response


@app.get("/api/v1/auth/callback")
async def salesforce_callback(code: str, request: Request):
    redirect_uri = os.getenv("SALESFORCE_REDIRECT_URI", "http://localhost:8000/api/v1/auth/callback")
    
    code_verifier = request.cookies.get("pkce_verifier")
    if not code_verifier:
        return {"error": "Missing PKCE verifier. Please try logging in again."}
    
    token_data = await exchange_token(code, redirect_uri, code_verifier)
    
    if not token_data:
        return {"error": "Failed to exchange token"}
    
    access_token = token_data.get("access_token")
    if not access_token:
        return {"error": "No access token in response"}
        
    # Redirect to frontend with token
    return RedirectResponse(f"http://localhost:3000?access_token={access_token}")


# --- CopilotKit AG-UI Endpoint ---
# Agents are cached by access_token to avoid recreating on every request.

import time
from typing import Dict, Tuple

# Cache structure: {access_token: (ADKAgent, created_timestamp)}
_agent_cache: Dict[str, Tuple[ADKAgent, float]] = {}
AGENT_CACHE_TTL = 3600  # 1 hour TTL


async def get_or_create_agent(access_token: str | None) -> ADKAgent:
    """
    Get a cached agent or create a new one.
    Agents are cached by access_token with a TTL.
    """
    cache_key = access_token or "__no_token__"
    current_time = time.time()
    
    # Check if we have a valid cached agent
    if cache_key in _agent_cache:
        agent, created_at = _agent_cache[cache_key]
        if current_time - created_at < AGENT_CACHE_TTL:
            print(f"[DEBUG] Using cached agent for token: {cache_key[:10]}...")
            return agent
        else:
            print(f"[DEBUG] Cached agent expired for token: {cache_key[:10]}...")
            del _agent_cache[cache_key]
    
    # Create new agent
    print(f"[DEBUG] Creating new agent for token: {cache_key[:10] if access_token else 'None'}...")
    adk_agent = await create_salesforce_adk_agent(access_token)
    
    agent = ADKAgent(
        adk_agent=adk_agent,
        app_name="salesforce_mcp_copilot",
        user_id="default",
    )
    
    # Cache the agent
    _agent_cache[cache_key] = (agent, current_time)
    print(f"[DEBUG] Cached agent, total cached: {len(_agent_cache)}")
    
    return agent

@app.post("/copilotkit")
async def copilotkit_endpoint(request: Request):
    """
    Custom CopilotKit endpoint that creates the ADK agent dynamically per request.
    This allows us to bind MCP tools using the access_token from the request.
    Agents are cached by access_token to avoid recreating on every request.
    """
    body = await request.json()
    
    print(f"[DEBUG] /copilotkit - Request keys: {list(body.keys())}")
    
    # Extract access_token from forwardedProps or state
    forwarded = body.get("forwardedProps", {})
    access_token = forwarded.get("access_token") if isinstance(forwarded, dict) else None
    
    if not access_token:
        state = body.get("state", {})
        access_token = state.get("access_token") if isinstance(state, dict) else None
    
    print(f"[DEBUG] /copilotkit - access_token present: {'Yes' if access_token else 'No'}")
    
    # Get or create cached agent
    agent = await get_or_create_agent(access_token)
    
    # Parse the request body into RunAgentInput
    try:
        input_data = RunAgentInput(**body)
    except Exception as e:
        print(f"[ERROR] Failed to parse RunAgentInput: {e}")
        return StreamingResponse(
            iter([f'data: {{"error": "{str(e)}"}}\n\n']),
            media_type="text/event-stream"
        )
    
    # Create event encoder for proper SSE formatting
    from ag_ui.encoder import EventEncoder
    accept_header = request.headers.get("accept")
    encoder = EventEncoder(accept=accept_header)
    
    # Run the agent and stream response
    async def stream_response():
        try:
            async for event in agent.run(input_data):
                yield encoder.encode(event)
        except Exception as e:
            print(f"[ERROR] Agent execution error: {e}")
            import traceback
            traceback.print_exc()
            yield f'data: {{"error": "{str(e)}"}}\n\n'
    
    return StreamingResponse(
        stream_response(), 
        media_type=encoder.get_content_type(),
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.get("/")
def read_root():
    return {"message": "Salesforce MCP Copilot Backend (ADK) is running"}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

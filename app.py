"""
Salesforce CPQ Rule Builder Backend using LangGraph.

FastAPI application that exposes a LangGraph agent for building
Salesforce CPQ rules via AG-UI protocol for CopilotKit integration.
"""

import os
import secrets
import hashlib
import base64
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from copilotkit import LangGraphAGUIAgent
from ag_ui_langgraph import add_langgraph_fastapi_endpoint

from rule_graph import graph
from salesforce import exchange_token

# Commented out ADK-related imports
# from agent import create_salesforce_adk_agent

load_dotenv()

# Create FastAPI app
app = FastAPI(title="Salesforce CPQ Rule Builder")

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
    code_challenge = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = (
        base64.urlsafe_b64encode(code_challenge).decode("ascii").rstrip("=")
    )
    return code_verifier, code_challenge


# --- OAuth Routes ---
@app.get("/api/v1/auth/salesforce")
async def salesforce_auth():
    client_id = os.getenv("SALESFORCE_CLIENT_ID")
    redirect_uri = os.getenv(
        "SALESFORCE_REDIRECT_URI", "http://localhost:8000/api/v1/auth/callback"
    )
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
        f"&prompt=login"
    )

    response = RedirectResponse(auth_url)
    response.set_cookie(
        key="pkce_verifier", value=code_verifier, httponly=True, max_age=600
    )
    return response


@app.get("/api/v1/auth/callback")
async def salesforce_callback(
    request: Request,
    code: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
):
    # 1. Handle Salesforce OAuth errors
    if error:
        print(f"[ERROR] OAuth Error: {error} - {error_description}")
        return JSONResponse(
            status_code=400,
            content={
                "error": error,
                "error_description": error_description
                or "An unknown OAuth error occurred.",
            },
        )

    if not code:
        return JSONResponse(
            status_code=400, content={"error": "Missing authorization code"}
        )

    redirect_uri = os.getenv(
        "SALESFORCE_REDIRECT_URI", "http://localhost:8000/api/v1/auth/callback"
    )

    code_verifier = request.cookies.get("pkce_verifier")
    if not code_verifier:
        return {"error": "Missing PKCE verifier. Please try logging in again."}

    token_data = await exchange_token(code, redirect_uri, code_verifier)

    if not token_data:
        return {"error": "Failed to exchange token"}

    access_token = token_data.get("access_token")
    instance_url = token_data.get("instance_url")
    if not access_token or not instance_url:
        return {"error": "Missing token or instance_url in response"}

    # Redirect to frontend with token and instance_url
    return RedirectResponse(
        f"http://localhost:4000?access_token={access_token}&instance_url={instance_url}"
    )


# --- CopilotKit LangGraph Endpoint using AG-UI Protocol ---
# This handles the AG-UI protocol automatically for proper CopilotKit integration
add_langgraph_fastapi_endpoint(
    app=app,
    agent=LangGraphAGUIAgent(
        name="salesforce_rule_agent",
        description="A Salesforce CPQ Rule Builder agent that helps create Validation, Selection, and Alert rules.",
        graph=graph,
    ),
    path="/copilotkit",
)


@app.get("/")
def read_root():
    return {"message": "Salesforce CPQ Rule Builder Backend is running"}


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

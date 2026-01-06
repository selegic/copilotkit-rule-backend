import os
import httpx
from typing import Optional

SALESFORCE_LOGIN_URL = "https://login.salesforce.com" # Or test.salesforce.com for sandbox

async def exchange_token(code: str, redirect_uri: str, code_verifier: str) -> Optional[dict]:
    client_id = os.getenv("SALESFORCE_CLIENT_ID")
    client_secret = os.getenv("SALESFORCE_CLIENT_SECRET")
    login_url = os.getenv("SALESFORCE_LOGIN_URL", SALESFORCE_LOGIN_URL)
    
    token_url = f"{login_url}/services/oauth2/token"
    
    data = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "code": code,
        "code_verifier": code_verifier
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.post(token_url, data=data)
        if response.status_code == 200:
            return response.json()
        print(f"Error exchanging token: {response.text}")
        return None

import sys
import os
from fastapi.testclient import TestClient

# Add current dir to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from app import app
    print("Successfully imported app.")
    
    with TestClient(app) as client:
        response = client.get("/")
        print(f"Root endpoint response: {response.status_code}")
        assert response.status_code == 200
        print("Root endpoint verified.")
        
except Exception as e:
    print(f"Startup failed: {e}")
    sys.exit(1)

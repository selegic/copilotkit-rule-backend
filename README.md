# Salesforce MCP Copilot — Backend

A FastAPI-based backend for the Salesforce CPQ Rule Generation Copilot. It uses **LangGraph** and **CopilotKit** to power an AI agent that generates Salesforce CPQ condition functions, and connects to Salesforce via OAuth 2.0 (PKCE) for metadata and API access.

## Prerequisites

- **Python** `>=3.12, <3.13`
- **Poetry** (Python dependency manager)

---

## Installing Poetry

### Option 1 — Official Installer (Recommended)

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

After installation, add Poetry to your `PATH` by following the instructions printed by the installer. Typically:

```bash
# Add to your ~/.bashrc, ~/.zshrc, or equivalent
export PATH="$HOME/.local/bin:$PATH"
```

Reload your shell:

```bash
source ~/.bashrc   # or source ~/.zshrc
```

Verify the installation:

```bash
poetry --version
```

### Option 2 — pipx

```bash
pipx install poetry
```

> For more details, see the [official Poetry installation docs](https://python-poetry.org/docs/#installation).

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/selegic/copilotkit-rule-backend.git
cd copilotkit-rule-backend
```

### 2. Install Dependencies

```bash
poetry install
```

This will create a virtual environment and install all dependencies defined in `pyproject.toml`.

### 3. Set Up Environment Variables

Create a `.env` file in the project root (this file is git-ignored):

```env
# Salesforce OAuth
SALESFORCE_CLIENT_ID=your_client_id
SALESFORCE_CLIENT_SECRET=your_client_secret
SALESFORCE_REDIRECT_URI=http://localhost:8124/api/v1/auth/callback
SALESFORCE_LOGIN_URL=https://login.salesforce.com
SALESFORCE_MCP_URL=https://api.salesforce.com/platform/mcp/v1-beta.2/sandbox/sobject-all

# LLM Provider
OPENAI_API_KEY=your_openai_api_key
MODEL_PROVIDER=openai

# Salesforce Credentials (for direct auth)
SF_USERNAME=your_sf_username
SF_PASSWORD=your_sf_password
SF_SECURITY_TOKEN=your_sf_security_token
SF_LOGIN_URL=https://login.salesforce.com

# Optional — Langfuse Tracing
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_BASE_URL=http://localhost:3100
LANGFUSE_TRACING_ENABLED=true

# Optional — LangSmith
LANGSMITH_API_KEY=your_langsmith_api_key
```

### 4. Run the Server

```bash
poetry run uvicorn ai_cpq_rulegen.main:app --reload
```

The server will start at **`http://localhost:8000`** by default (with `--reload` for hot-reloading during development).

> You can also run via the built-in entry point:
> ```bash
> poetry run python -m ai_cpq_rulegen.main
> ```
> This starts the server on port **`8124`** as configured in `main.py`.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/api/v1/auth/salesforce` | Initiates Salesforce OAuth 2.0 (PKCE) login |
| `GET` | `/api/v1/auth/callback` | OAuth callback — exchanges code for access token |
| `POST` | `/` | AG-UI / CopilotKit agent endpoint |

---

## Project Structure

```
backend/
├── ai_cpq_rulegen/          # Main application package
│   ├── main.py              # FastAPI app, OAuth routes, agent endpoint
│   ├── advanced_condition_function_agent.py  # LangGraph agent definition
│   └── models/              # Data models
├── rule_deepagent/          # Deep agent module
├── salesforce.py            # Salesforce token exchange utility
├── pyproject.toml           # Poetry project & dependency config
├── poetry.lock              # Locked dependency versions
├── langgraph.json           # LangGraph configuration
└── .env                     # Environment variables (git-ignored)
```

---

## Tech Stack

- **[FastAPI](https://fastapi.tiangolo.com/)** — Web framework
- **[LangGraph](https://langchain-ai.github.io/langgraph/)** — Agent orchestration
- **[CopilotKit](https://docs.copilotkit.ai/)** — Frontend ↔ agent protocol (AG-UI)
- **[LangChain](https://python.langchain.com/)** — LLM abstractions
- **[Langfuse](https://langfuse.com/)** — Observability & tracing (optional)
- **[Poetry](https://python-poetry.org/)** — Dependency management

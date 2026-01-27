import os
import asyncio
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
from .advanced_condition_function_agent import create_advanced_rule_agent

from fastapi import FastAPI
import uvicorn
from copilotkit import LangGraphAGUIAgent
from ag_ui_langgraph import add_langgraph_fastapi_endpoint


load_dotenv()

# Initialize Langfuse callback handler for tracing
# Uses LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, and LANGFUSE_BASE_URL from environment
langfuse_handler = LangfuseCallbackHandler()

# Create model with Langfuse callback for automatic tracing
model = ChatOpenAI(model="gpt-5-mini", temperature=0, callbacks=[langfuse_handler])

# Create the graph synchronously by running the async function
graph = create_advanced_rule_agent(model)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Lifespan context manager for FastAPI app."""
    # Startup
    yield
    # Shutdown: flush Langfuse traces
    langfuse_handler.flush()


app = FastAPI(lifespan=lifespan)
add_langgraph_fastapi_endpoint(
    app=app,
    agent=LangGraphAGUIAgent(
        name="agent",  # the name of your agent defined in langgraph.json
        description="CPQ Condition Function Agent",
        graph=graph,  # the graph object from your langgraph import
    ),
    path="/",
)


# add new route for health check
@app.get("/health")
def health():
    """Health check."""
    return {"status": "ok"}


def main():
    """Run the uvicorn server."""
    port = int(os.getenv("PORT", "8124"))
    uvicorn.run(
        "ai_cpq_rulegen.main:app",  # Correct module path
        host="0.0.0.0",
        port=port,
        reload=True,
    )


if __name__ == "__main__":
    main()

"""
Salesforce MCP Agent using Google ADK.

This agent uses Google ADK with McpToolset to connect to the Salesforce MCP server.
Configured to use OpenAI models via LiteLlm.
"""

import os
from dotenv import load_dotenv

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams

load_dotenv()


async def create_salesforce_adk_agent(access_token: str | None = None) -> Agent:
    """
    Create an ADK agent with Salesforce MCP tools.
    
    Args:
        access_token: The Salesforce access token for MCP authentication.
        
    Returns:
        An ADK Agent configured with Salesforce MCP tools.
    """
    print(f"[DEBUG] Creating ADK agent with access_token: {'Yes' if access_token else 'No'}")
    
    tools = []
    
    if access_token:
        server_url = os.getenv("SALESFORCE_MCP_URL")
        if server_url:
            print(f"[DEBUG] Connecting to MCP server: {server_url}")
            
            # Create MCP toolset with HTTP connection to Salesforce MCP server
            toolset = McpToolset(
                connection_params=StreamableHTTPConnectionParams(
                    url=server_url,
                    headers={"Authorization": f"Bearer {access_token}"}
                )
            )
            
            # Load tools from the MCP server
            try:
                mcp_tools = await toolset.get_tools()
                tools.extend(mcp_tools)
                print(f"[DEBUG] Loaded {len(mcp_tools)} tools from MCP server")
                for tool in mcp_tools:
                    print(f"[DEBUG]   - {getattr(tool, 'name', 'unknown')}")
            except Exception as e:
                print(f"[ERROR] Failed to load MCP tools: {e}")
                raise e
        else:
            print("[DEBUG] SALESFORCE_MCP_URL not set, no MCP tools loaded")
    else:
        print("[DEBUG] No access token provided, no MCP tools loaded")
    
    # Create the ADK Agent with OpenAI model via LiteLlm
    agent = Agent(
        name="salesforce_assistant",
        model=LiteLlm(model="openai/gpt-5-mini"),
        instruction="""You are a helpful Salesforce assistant. You have access to Salesforce tools to help users query, create, update, and manage Salesforce data.
            When a user asks about Salesforce objects or data, use the appropriate tools to help them. Be concise and helpful.""",
        tools=tools,
    )
    
    print("[DEBUG] ADK Agent created successfully")
    return agent

from copilotkit import CopilotKitMiddleware, CopilotKitState
from deepagents.graph import create_deep_agent
from langchain_openai import ChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel
from langchain.agents.middleware import AgentMiddleware
from backend.ai_cpq_rulegen.advanced_condition_function_agent import ConditionProcessorAgentState
from .prompt import DEEP_AGENT_PROMPT

class RuleState(CopilotKitState):
    

class StateMiddleware(AgentMiddleware):
    def __init__(self):
        self.state_schema = ConditionProcessorAgentState
        super().__init__()

def create_rule_deepagent(
    model: BaseChatModel = ChatOpenAI(model="gpt-4o", temperature=0)
):
    agent = create_deep_agent(
        model=model,
        system_prompt=DEEP_AGENT_PROMPT,
        middleware=[CopilotKitMiddleware(),StateMiddleware()],
    )


graph = create_rule_deepagent()
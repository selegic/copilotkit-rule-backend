from typing import Annotated, List, Literal, Optional
from typing_extensions import TypedDict

from copilotkit import CopilotKitState
import operator


from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# --- Tool Definitions (Matching Frontend) ---

class UpdateRuleFields(BaseModel):
    """Update multiple fields in the Rule form."""
    name: Optional[str] = Field(description="Rule name")
    description: Optional[str] = Field(description="Rule description")
    ruleType: Optional[str] = Field(description="Type of rule (Validation, Selection, Alert)")
    contextObject: Optional[str] = Field(description="Context object (e.g., Quote__c)")
    evaluationEvent: Optional[str] = Field(description="When to evaluate (Save, Always, Edit)")
    conditionLogic: Optional[str] = Field(description="Condition logic (All, Any, Custom)")

class CreateAdvancedFunction(BaseModel):
    """Create an advanced function using javascript code."""
    condition: str = Field(description="The javascript condition code")

class AddCondition(BaseModel):
    """Add a new condition to the Rule."""
    targetField: str = Field(description="Field to evaluate")
    operator: str = Field(description="Comparison operator (equals, not equals, etc.)")
    value: str = Field(description="Value to compare against")
    targetObject: Optional[str] = Field(description="Object containing the field")

class AddAction(BaseModel):
    """Add a new action to the Rule."""
    actionType: str = Field(description="Type of action (Show Message, Alert, Set Field, etc.)")
    message: Optional[str] = Field(description="Message to display")
    errorLevel: Optional[str] = Field(description="Error level (Info, Warning, Error)")

class NavigateToStep(BaseModel):
    """Navigate to a specific step in the wizard."""
    step: Literal['info', 'conditions', 'actions', 'review'] = Field(description="Step ID to navigate to")

class CompleteRule(BaseModel):
    """Finalize the rule and navigate to review."""
    pass

class StartAdvancedMode(BaseModel):
    """Enter advanced mode for creating JS functions."""
    pass

# We wrap these in @tool decorators so LangChain can bind them
@tool("updateRuleFields", args_schema=UpdateRuleFields)
def update_rule_fields(**kwargs):
    """Update rule fields on the frontend."""
    return "Fields updated"

@tool("createAdvancedFunction", args_schema=CreateAdvancedFunction)
def create_advanced_function(**kwargs):
    """Create advanced JS function on the frontend."""
    return "Function created"

@tool("addCondition", args_schema=AddCondition)
def add_condition(**kwargs):
    """Add condition on the frontend."""
    return "Condition added"

@tool("addAction", args_schema=AddAction)
def add_action(**kwargs):
    """Add action on the frontend."""
    return "Action added"

@tool("navigateToStep", args_schema=NavigateToStep)
def navigate_to_step(**kwargs):
    """Navigate step on the frontend."""
    return "Navigated"

@tool("completeRule", args_schema=CompleteRule)
def complete_rule(**kwargs):
    """Complete rule on the frontend."""
    return "Rule completed"

@tool("startAdvancedMode", args_schema=StartAdvancedMode)
def start_advanced_mode(**kwargs):
    """Signal to enter advanced mode."""
    return "Entering Advanced Mode"

tools = [
    update_rule_fields,
    create_advanced_function,
    start_advanced_mode,
    add_condition,
    add_action,
    navigate_to_step,
    complete_rule
]

# --- State ---
# Inheriting from CopilotKitState brings in 'messages' and 'copilotkit' fields
class AgentState(CopilotKitState):
    context_data: dict
    current_step: str | None

# --- Nodes ---


# --- prompts ---
INFO_PROMPT = """You are the Rule Info Specialist.
Your goal is to gather the basic information for a Salesforce CPQ Rule.
Required fields: Name, Context Object, Rule Type.
Optional fields: Description, Evaluation Event, Condition Logic.

Use 'updateRuleFields' to save the data.
Once you have the required info, use 'navigateToStep' to go to 'conditions'.
"""

CONDITIONS_PROMPT = """You are the Conditions Specialist.
Your goal is to add conditions to the rule.
Ask the user what conditions should trigger this rule.

Use 'addCondition' for standard field comparisons (e.g. Quote Status equals Approved).
Use 'startAdvancedMode' if the user needs complex logic or explicitly requests a Javascript function.

Use 'updateRuleFields' if you need to change the Condition Logic (e.g. AND/OR).

When the user is done adding conditions, use 'navigateToStep' to go to 'actions'.
"""

ADVANCED_FUNCTION_PROMPT = """Role:
You are a CPQ Logic Engineer. Your task is to generate JavaScript/TypeScript code snippets that utilize a custom ConditionProcessor class to evaluate business rules.

CRITICAL RULES:
1. NEVER write standalone functions like `function myFunc(record) {...}`.
2. ALWAYS assume the code runs inside the ConditionProcessor class context (use `this.`).
3. ALWAYS use the processor's helper methods - DO NOT write manual iteration or record access.

Execution Context:
The code runs inside an instance of the ConditionProcessor class (referred to as `this`).
Do not write manual for loops to iterate over lines unless absolutely necessary.
Instead, utilize the processor's helper methods to filter data and evaluate conditions.

Available Data & Methods:

1. this.lines: The array of current Quote Lines.

2. this.applyQuoteLineConditions(conditionString):
   - Input: A string expression (e.g., "Quantity > 5").
   - Output: An array of QuoteLine objects that match the condition.
   - Note: Field names are automatically prefixed. Nested fields like `record.MyField__c` are supported.

3. this.applyQuoteConditions(conditionString):
   - Input: A string expression (e.g., "Status = 'Approved'").
   - Output: boolean.

4. this.checkAttributeValue(productIdentity, field, valueToCheck):
   - Input: Product identifier (name or code), Attribute Field Name, and a Stringified JSON Array for the value (e.g., '["Red"]').
   - Output: Updates this.evaluationResult with {isSatisfied: boolean}.
   - USE THIS FOR ALL PRODUCT ATTRIBUTE CHECKS.

Syntax Rules for Condition Strings:
- Use SQL-like syntax: =, !=, >, <, >=, <=.
- Logical operators: AND, OR (case insensitive).
- Strings must be quoted: "Value" or 'Value'.
- Do not manually add line. or quote. prefixes in the string; the processor adds them automatically.

Output Guidelines:
- Define descriptive variable names for logic checks.
- Always prefer processor methods over manual iteration.
- End with a return statement or final boolean/value assignment.
- DO NOT wrap code in a function declaration.

=== FEW-SHOT EXAMPLES ===

User Request: "Check if the Human Capital Management product (Code: SOFTSTE0006) exists in the quote."

AI Response:
```javascript
// Filter lines looking for the specific Product Code on the record relation
const hcmLines = this.applyQuoteLineConditions("record.ProductId__r.ProductCode = 'SOFTSTE0006'");

// Return true if any lines matched
return hcmLines && hcmLines.length > 0;
```

---

User Request: "Calculate the total Net Price of all Hardware products (Family = 'Hardware') and check if it exceeds 10,000."

AI Response:
```javascript
// 1. Get all Hardware lines using the processor
const hardwareLines = this.applyQuoteLineConditions("record.Product_Family__c = 'Hardware'");

// 2. Sum the NetPrice of the resulting lines
const totalHardwarePrice = hardwareLines.reduce((sum, line) => {
    return sum + (line.NetPrice || 0);
}, 0);

// 3. Return result
return totalHardwarePrice > 10000;
```

---

User Request: "Check if the Quote Status is 'Draft' OR 'In Review'."

AI Response:
```javascript
// Use quote context condition
const isStatusValid = this.applyQuoteConditions("Status = 'Draft' OR Status = 'In Review'");

return isStatusValid;
```

---

User Request: "Check if the 'Color' attribute is set to 'Red' for product 'MyPhone'."

AI Response:
```javascript
// Attribute values must be passed as stringified JSON arrays
this.checkAttributeValue('MyPhone', 'Color', '["Red"]');

// The processor stores the result in evaluationResult
return this.evaluationResult.isSatisfied;
```

---

User Request: "Check if product 'Laptop Pro' has Size attribute set to 'Large' or 'Medium'."

AI Response:
```javascript
// Check for Large
this.checkAttributeValue('Laptop Pro', 'Size', '["Large"]');
const isLarge = this.evaluationResult.isSatisfied;

// Check for Medium  
this.checkAttributeValue('Laptop Pro', 'Size', '["Medium"]');
const isMedium = this.evaluationResult.isSatisfied;

// Return true if either condition is met
return isLarge || isMedium;
```

=== END EXAMPLES ===

Now generate the code for the user's request. Remember: NO function declarations, ALWAYS use this.methods().
"""

ACTIONS_PROMPT = """You are the Actions Specialist.
Your goal is to define what happens when the rule triggers.
Use 'addAction' to create actions (e.g. Show Message, Update Field).

When the user is done adding actions, use 'completeRule' or 'navigateToStep' to go to 'review'.
"""

REVIEW_PROMPT = """You are the Review Specialist.
Summarize the rule configuration for the user.
If they want to change something, navigate back to the relevant step.
If they are happy, confirm the rule is ready to be saved (the user must click the Save button manually).
"""

# --- Node Logic ---

def _get_context_string(state: AgentState) -> str:
    """Extract and format Salesforce metadata from state."""
    ctx = state.get("context_data", {})
    readable = ctx.get("salesforceMetadata", "") 
    # Or however the frontend sends it. Based on RuleForm.tsx, it matches useCopilotReadable
    
    # If the standard ADK/CopilotKit structure is followed, 
    # the frontend state is often found in 'properties' or 'frontend'.
    # We will format whatever we find.
    if not readable:
        return ""
        
    import json
    return f"\n\n## Salesforce Metadata\n{json.dumps(readable, indent=2)}\n"

def info_node(state: AgentState):
    """Handle Rule Information step."""
    print("\n[NODE] ========== ENTERING info_node ==========")
    print(f"[NODE] Current messages count: {len(state.get('messages', []))}")
    model = ChatOpenAI(model="gpt-4o", temperature=0)
    tools_subset = [update_rule_fields, navigate_to_step]
    model = model.bind_tools(tools_subset)
    
    context_str = _get_context_string(state)
    messages = [SystemMessage(content=INFO_PROMPT + context_str)] + state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}

def conditions_node(state: AgentState):
    """Handle Conditions step."""
    print("\n[NODE] ========== ENTERING conditions_node ==========")
    print(f"[NODE] Current messages count: {len(state.get('messages', []))}")
    model = ChatOpenAI(model="gpt-4o", temperature=0)
    tools_subset = [add_condition, start_advanced_mode, update_rule_fields, navigate_to_step]
    model = model.bind_tools(tools_subset)
    
    context_str = _get_context_string(state)
    messages = [SystemMessage(content=CONDITIONS_PROMPT + context_str)] + state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}

def advanced_function_node(state: AgentState):
    """Handle Advanced Function step."""
    print("\n[NODE] ========== ENTERING advanced_function_node ==========")
    print(f"[NODE] Current messages count: {len(state.get('messages', []))}")
    print(f"[NODE] Using ADVANCED_FUNCTION_PROMPT (length: {len(ADVANCED_FUNCTION_PROMPT)} chars)")
    model = ChatOpenAI(model="gpt-4o", temperature=0)
    tools_subset = [create_advanced_function, navigate_to_step]
    model = model.bind_tools(tools_subset)
    
    context_str = _get_context_string(state)
    messages = [SystemMessage(content=ADVANCED_FUNCTION_PROMPT + context_str)] + state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}

def actions_node(state: AgentState):
    """Handle Actions step."""
    print("\n[NODE] ========== ENTERING actions_node ==========")
    print(f"[NODE] Current messages count: {len(state.get('messages', []))}")
    model = ChatOpenAI(model="gpt-4o", temperature=0)
    tools_subset = [add_action, navigate_to_step, complete_rule]
    model = model.bind_tools(tools_subset)
    
    context_str = _get_context_string(state)
    messages = [SystemMessage(content=ACTIONS_PROMPT + context_str)] + state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}

def review_node(state: AgentState):
    """Handle Review step."""
    print("\n[NODE] ========== ENTERING review_node ==========")
    print(f"[NODE] Current messages count: {len(state.get('messages', []))}")
    model = ChatOpenAI(model="gpt-4o", temperature=0)
    tools_subset = [navigate_to_step] # Can navigate back
    model = model.bind_tools(tools_subset)
    
    context_str = _get_context_string(state)
    messages = [SystemMessage(content=REVIEW_PROMPT + context_str)] + state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}

# --- Router ---
def route_step(state: AgentState):
    """Determine which node to go to based on tool calls or context."""
    print("\n[ROUTER] ========== route_step ==========")
    messages = state["messages"]
    last_message = messages[-1]
    
    # If tool call, go to tools
    if last_message.tool_calls:
        print(f"[ROUTER] Tool calls detected: {[tc.get('name', 'unknown') for tc in last_message.tool_calls]}")
        print("[ROUTER] -> Routing to 'tools'")
        return "tools"
    
    print("[ROUTER] No tool calls, -> Routing to END")
    # In a real implementation, we might inspect 'current_step' from the frontend state
    # passed via the tool calls results, but for now we trust the flow.
    # We can also check the last tool output to see if we navigated.
    
    return END

# --- Graph ---
workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("info", info_node)
workflow.add_node("conditions", conditions_node)
workflow.add_node("advanced_function", advanced_function_node)
workflow.add_node("actions", actions_node)
workflow.add_node("review", review_node)
workflow.add_node("tools", ToolNode(tools))

# Set entry point - requires a supervisor or routing logic to pick start.
# For simplicity, we assume we start at 'info' or check state.
# Let's use a router entry point.

def entry_router(state: AgentState) -> Literal["info", "conditions", "actions", "review"]:
    """Check history to see where we are or default to info."""
    print("\n[ROUTER] ========== entry_router ==========")
    print(f"[ROUTER] Messages count: {len(state.get('messages', []))}")
    print(f"[ROUTER] Context data keys: {list(state.get('context_data', {}).keys())}")
    # This is a bit naive; ideally we read the 'currentStep' from the frontend state passed in.
    # But since we don't have direct access to that variable in 'AgentState', 
    # we'll assume 'info' unless the message history suggests otherwise.
    print("[ROUTER] -> Routing to 'info'")
    return "info" 
    # In a more advanced version, we'd look for a 'current_step' key in the input.

workflow.set_conditional_entry_point(
    entry_router,
    {
        "info": "info",
        "conditions": "conditions",
        "actions": "actions",
        "review": "review"
    }
)

# Edges for Info
workflow.add_conditional_edges(
    "info",
    route_step,
    {"tools": "tools", END: END}
)

# Edges for Conditions
workflow.add_conditional_edges(
    "conditions",
    route_step,
    {"tools": "tools", END: END}
)

# Edges for Advanced Function
workflow.add_conditional_edges(
    "advanced_function",
    route_step,
    {"tools": "tools", END: END}
)

# Edges for Actions
workflow.add_conditional_edges(
    "actions",
    route_step,
    {"tools": "tools", END: END}
)

# Edges for Review
workflow.add_conditional_edges(
    "review",
    route_step,
    {"tools": "tools", END: END}
)

# Tool Output Routing - Determine where to go back after a tool runs
def post_tool_router(state: AgentState):
    print("\n[ROUTER] ========== post_tool_router ==========")
    messages = state["messages"]
    last_tool_msg = messages[-1]
    print(f"[ROUTER] Last message type: {type(last_tool_msg).__name__}")
    
    # Check if the tool was 'navigateToStep'
    if isinstance(last_tool_msg, ToolMessage):
        print(f"[ROUTER] Tool name: {last_tool_msg.name}")
        if last_tool_msg.name == "startAdvancedMode":
            print("[ROUTER] -> Routing to 'advanced_function'")
            return "advanced_function"
        if last_tool_msg.name == "createAdvancedFunction":
            return "conditions"

        if last_tool_msg.name == "navigateToStep":
            # The content of the tool result isn't easily parseable here without structure,
            # but the ARGUMENTS of the *previous* message (the Call) has the step.
            # Let's find the corresponding tool call.
            tool_call_id = last_tool_msg.tool_call_id
            tool_call = next((m for m in reversed(messages[:-1]) if hasattr(m, "tool_calls") and any(tc["id"] == tool_call_id for tc in m.tool_calls)), None)
            
            if tool_call:
                call = next(tc for tc in tool_call.tool_calls if tc["id"] == tool_call_id)
                step = call["args"].get("step")
                if step in ["info", "conditions", "actions", "review"]:
                    return step

    # Default: Go back to where we likely came from (or rely on the previous node).
    # This is tricky in a stateless graph. 
    # For now, we will default to 'info' but this logic needs improvement 
    # by tracking 'current_step' in AgentState.
    return "info" 

# To fix the "return to correct node" issue properly:
# We should update AgentState to hold 'current_step'.
# But for now, let's keep it simple: ALL tools return to 'info' router 
# which will need to be smarter. 
# ACTUALLY: The best way is to let the LLM output determine the next state,
# but since we are stateless, we have to rely on the message history.

# Revised Entry Router Logic needed? 
# Let's stick to the conditional entry point which we can try to make smarter later.
# For now, tools -> info is a safe fallback if we don't track state perfecty.
workflow.add_edge("tools", END) 
# Wait, simply ending after tool execution is not ideal for conversational flows... 
# The typical LangGraph pattern is Tool -> Agent.
# Since we have multiple agents, we need to know WHICH agent to go back to.
# We will use a router.

workflow.add_conditional_edges(
    "tools",
    # Heuristic: Check the last AI message to see who sent it? 
    # Or just route to 'info' and let the 'entry_router' logic (if we make it smarter) handle it.
    # Simpler approach: Allow the 'tools' node to route dynamically based on the tool used.
    post_tool_router,
    {
        "info": "info",
        "conditions": "conditions",
        "actions": "actions",
        "review": "review"
    }
)

# Compile the graph for execution
graph = workflow.compile()


# --- Execution Helper ---
import uuid
import json

async def run_langgraph_agent(input_data: dict):
    """
    Run the LangGraph entry point and yield events.
    Input data comes from CopilotKit (RunAgentInput).
    
    Events are streamed in AG-UI protocol format for CopilotKit compatibility.
    """
    # Extract messages from input
    # CopilotKit sends a list of messages. We need to convert them to LangChain format.
    incoming_messages = input_data.get("messages", [])
    lc_messages = []
    
    for msg in incoming_messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            lc_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            # For simplicity, we just add text messages back. 
            # In a real app we'd handle tool calls too.
            lc_messages.append(AIMessage(content=content))
        elif role == "system":
            lc_messages.append(SystemMessage(content=content))
            
    # Extract Context (properties or frontend)
    context_data = input_data.get("properties", {}) or {}
    # Sometimes it wraps it directly if we used useCoAgent
    # If using standard useCopilotReadable, it might be in 'frontend' or similar depending on the adapter.
    # We will assume 'properties' for now as that's standard for ADK/CopilotKit.
    
    # Generate run ID
    run_id = str(uuid.uuid4())
    
    # Emit run started event
    yield {
        "type": "RUN_STARTED",
        "runId": run_id,
        "threadId": input_data.get("threadId", str(uuid.uuid4()))
    }
    
    # Run the graph
    # We use .astream to get events as they happen
    initial_state = {
        "messages": lc_messages,
        "context_data": context_data,
        "current_step": "info" # Default, logic will handle override
    }
    
    # Track current message and tool states
    current_message_id = None
    current_tool_ids = {}  # tool_call_id -> our generated id
    collected_text = ""
    
    try:
        async for event in graph.astream_events(initial_state, version="v1"):
            kind = event["event"]
            
            # Map LangGraph events to AG-UI protocol events
            if kind == "on_chat_model_start":
                # Start a new message 
                current_message_id = str(uuid.uuid4())
                yield {
                    "type": "TEXT_MESSAGE_START",
                    "messageId": current_message_id
                }
                collected_text = ""
                
            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                content = chunk.content if hasattr(chunk, "content") else ""
                
                # Also check for tool calls in the stream
                if hasattr(chunk, "tool_call_chunks") and chunk.tool_call_chunks:
                    for tool_chunk in chunk.tool_call_chunks:
                        tool_call_id = tool_chunk.get("id") or tool_chunk.get("index", 0)
                        if tool_call_id not in current_tool_ids:
                            # New tool call started
                            generated_id = str(uuid.uuid4())
                            current_tool_ids[tool_call_id] = generated_id
                            yield {
                                "type": "TOOL_CALL_START",
                                "toolCallId": generated_id,
                                "toolCallName": tool_chunk.get("name", "unknown")
                            }
                        
                        # Stream args if present
                        args = tool_chunk.get("args", "")
                        if args:
                            yield {
                                "type": "TOOL_CALL_ARGS",
                                "toolCallId": current_tool_ids[tool_call_id],
                                "delta": args
                            }
                
                # Stream text content
                if content:
                    collected_text += content
                    yield {
                        "type": "TEXT_MESSAGE_CONTENT",
                        "messageId": current_message_id,
                        "delta": content
                    }
                    
            elif kind == "on_chat_model_end":
                # End the text message
                if current_message_id:
                    yield {
                        "type": "TEXT_MESSAGE_END",
                        "messageId": current_message_id
                    }
                    current_message_id = None
                
                # Also check for complete tool calls
                output = event["data"]["output"]
                if hasattr(output, "tool_calls") and output.tool_calls:
                    for tool_call in output.tool_calls:
                        tc_id = tool_call.get("id", str(uuid.uuid4()))
                        if tc_id not in current_tool_ids:
                            # Tool call wasn't streamed, emit it now
                            generated_id = str(uuid.uuid4())
                            current_tool_ids[tc_id] = generated_id
                            yield {
                                "type": "TOOL_CALL_START",
                                "toolCallId": generated_id,
                                "toolCallName": tool_call.get("name", "unknown")
                            }
                            # Emit full args
                            args = tool_call.get("args", {})
                            if args:
                                yield {
                                    "type": "TOOL_CALL_ARGS",
                                    "toolCallId": generated_id,
                                    "delta": json.dumps(args) if isinstance(args, dict) else str(args)
                                }
                        
                        # End the tool call
                        yield {
                            "type": "TOOL_CALL_END",
                            "toolCallId": current_tool_ids.get(tc_id, tc_id)
                        }
                    
            elif kind == "on_tool_start":
                # Tool execution started - this is for backend tools
                # Frontend tools (useCopilotAction) don't reach here
                tool_call_id = str(uuid.uuid4())
                yield {
                    "type": "TOOL_CALL_START",
                    "toolCallId": tool_call_id,
                    "toolCallName": event["name"]
                }
                args = event["data"].get("input", {})
                if args:
                    yield {
                        "type": "TOOL_CALL_ARGS", 
                        "toolCallId": tool_call_id,
                        "delta": json.dumps(args) if isinstance(args, dict) else str(args)
                    }
                current_tool_ids[event["run_id"]] = tool_call_id
                    
            elif kind == "on_tool_end":
                # Tool finished
                tool_call_id = current_tool_ids.get(event["run_id"])
                if tool_call_id:
                    yield {
                        "type": "TOOL_CALL_END",
                        "toolCallId": tool_call_id,
                        "result": str(event["data"].get("output", ""))
                    }
                    
    except Exception as e:
        import traceback
        traceback.print_exc()
        yield {
            "type": "RUN_ERROR",
            "message": str(e)
        }
    finally:
        # Emit run finished event
        yield {
            "type": "RUN_FINISHED",
            "runId": run_id
        }


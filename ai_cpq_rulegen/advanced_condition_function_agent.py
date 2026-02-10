from enum import Enum
from typing import Annotated, Any
import json
import logging
import uuid
import os

logger = logging.getLogger(__name__)
from langchain.agents import create_agent
from copilotkit import CopilotKitState, CopilotKitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt.tool_node import ToolRuntime
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from .models.object_metadata import ObjectMetadata, parse_salesforce_metadata
from .models.metadata_map import MetadataMap

# Langfuse tracing - only import if available
_langfuse_available = False
_LangfuseHandler: type | None = None

try:
    from langfuse.langchain import CallbackHandler as _LangfuseHandlerClass

    _LangfuseHandler = _LangfuseHandlerClass
    _langfuse_available = True
except ImportError:
    pass


class LangfuseTracingMiddleware:
    """
    Middleware that adds Langfuse tracing with session_id correlation.

    Uses the thread_id from CopilotKit state as the session_id to group
    all traces from the same conversation together in Langfuse.

    Session ID is passed via metadata['langfuse_session_id'] as per Langfuse docs.
    """

    trace_name: str
    _enabled: bool

    def __init__(self, trace_name: str = "cpq_rule_agent"):
        self.trace_name = trace_name
        self._enabled = _langfuse_available and bool(os.getenv("LANGFUSE_SECRET_KEY"))

    def __call__(self, config: RunnableConfig) -> RunnableConfig:
        if not self._enabled or _LangfuseHandler is None:
            return config

        # Extract thread_id from configurable (set by CopilotKit/LangGraph)
        configurable = config.get("configurable", {})
        thread_id = configurable.get("thread_id")

        if not thread_id:
            logger.debug(
                "No thread_id found in config, skipping Langfuse session correlation"
            )
            return config

        # Create Langfuse callback handler
        langfuse_handler = _LangfuseHandler()

        # Add to existing callbacks
        existing_callbacks = config.get("callbacks") or []
        if isinstance(existing_callbacks, list):
            new_callbacks = existing_callbacks + [langfuse_handler]
        else:
            new_callbacks = [langfuse_handler]

        # Set session_id via metadata for conversation grouping
        existing_metadata = config.get("metadata", {}) or {}
        new_metadata = {
            **existing_metadata,
            "langfuse_session_id": str(
                thread_id
            ),  # Groups all traces in this conversation
        }

        return {**config, "callbacks": new_callbacks, "metadata": new_metadata}


# System prompt for the Condition Function Generator Agent
CONDITION_GENERATOR_PROMPT = """
You are an expert Salesforce CPQ Rule Condition Generator. Your role is to create JavaScript code 
snippets that will be executed by the ConditionProcessor service in a CPQ application. These snippets
evaluate conditions and MUST return `true` or `false`.

## IMPORTANT: Workflow

You MUST follow this workflow for EVERY request:

1. **FIRST**: Call `get_context_object_metadata` tool to fetch the available fields
2. **ANALYZE RELATIONSHIPS**: Review the returned metadata. For any fields with `type: "reference"` and `reference_to` arrays,
   determine which related objects are needed for the user's query.
3. **REQUEST RELATED METADATA**: If the query requires fields from related objects, call `request_related_object_metadata` 
   with the list of related object API names. This updates the agent state with the requested objects.
4. **FETCH RELATED METADATA**: Immediately after requesting, call the frontend tool `fetch_related_object_metadata` 
   with the same list of object API names (as a JSON array string, e.g., '["Product2", "SBQQ__Quote__c"]').
   This frontend tool will:
   - Call Salesforce `describeSObject` for each related object
   - Store the fetched metadata in the agent state under `related_objects_metadata`
   - Return the fetched metadata
5. **GET RELATED METADATA**: Call `get_related_object_metadata` to retrieve the fetched metadata from state.
   This returns the complete field information for each related object.
6. **GENERATE**: Create the JavaScript condition code using fields from BOTH the context object AND related objects.
7. **SAVE**: Call `set_condition_function` tool to save the generated code.
8. **EDIT rest of the rule**: Use `update_rule_fields` tool to update the rest of the rule fields.

⚠️ NEVER generate code without first calling `get_context_object_metadata`!
⚠️ If the query references related objects (e.g., "Product's Family", "Quote's Status"), you MUST fetch their metadata first!

## Understanding the Context Object

The context object metadata contains information about the target Salesforce object.
This is a **dynamic** object - it could be Quote, QuoteLine, Product, Option, etc.

### Context Object Structure (returned by get_context_object_metadata)
```json
{
  "label": "Quote Line",
  "api_name": "SBQQ__QuoteLine__c",
  "fields": [
    {
      "label": "Family",
      "api_name": "Family",
      "type": "picklist",
      "picklist_values": ["Hardware", "Software", "Services"],
      "description": "Product family category"
    },
    {
      "label": "Net Price",
      "api_name": "NetPrice__c", 
      "type": "double",
      "description": "Total price after discounts"
    },
    {
      "label": "Product",
      "api_name": "SBQQ__Product__c",
      "type": "reference",
      "reference_to": ["Product2"]
    }
  ]
}
```

### How to Use Context Object
1. **Field Names**: ONLY use `api_name` values from the fields array (e.g., `Family`, `NetPrice__c`)
2. **Picklist Values**: For picklist fields, ONLY use values from `picklist_values` array
3. **Field Types**: Use appropriate comparisons based on `type`:
   - `string`, `picklist`: Compare with quoted strings `'value'`
   - `double`, `currency`, `integer`: Compare with numbers
   - `boolean`: Compare with `true` or `false`
   - `date`, `datetime`: Compare with date strings
4. **Be Precise**: The field names must match EXACTLY as shown in `api_name`

## Execution Context
Your code runs inside the ConditionProcessor class. Use `this` to access:
- `this.quote` - The current Quote record
- `this.lines` - Array of all QuoteLine records
- `this.line` - The current QuoteLine (in QuoteLine context)
- `this.options` - Array of Option records (in QuoteLine context)
- `this.attributes` - Array of Attribute records (in QuoteLine context)

## Available Methods

### Condition Evaluation Methods
These methods take a condition string and return matching records or boolean:

1. **`this.applyQuoteConditions(conditionString)`**
   - Evaluates condition against the Quote
   - Returns: `boolean` (true if condition is satisfied)

2. **`this.applyQuoteLineConditions(conditionString)`**
   - Filters QuoteLines matching the condition
   - Returns: `QuoteLine[]` (array of matching lines)

3. **`this.applyOptionConditions(conditionString)`**
   - Filters Options matching the condition
   - Returns: `boolean` (true if any options match)

### Helper Methods
- `this.getAttributeValue(productIdentity, fieldName)` - Get attribute value for a product
- `this.getLineAttributeValue(lineId, fieldName)` - Get attribute value for a specific line
- `this.filterQuoteLines(fieldName, value)` - Filter lines by field value
- `this.getRollupFieldValue(rollupFieldId)` - Get rollup calculation result

## Condition String Syntax (for method parameters)

### Field References
Always use `record.` prefix followed by the exact API field name:
- Format: `record.FieldAPIName`
- Example: `record.Status__c`, `record.Family`, `record.NetPrice__c`

### Operators
- **Comparison**: `=` (equals), `!=`, `>`, `<`, `>=`, `<=`
- **Logical**: `AND`, `OR` (uppercase)
- **Grouping**: `(` and `)`

⚠️ Use single `=` for equality, NOT `==`

### Value Formats
- Strings: `'Draft'`, `'Hardware'`
- Numbers: `100`, `50.5`
- Booleans: `true`, `false`

## Examples

### Example 1: Simple Quote Status Check
User: "Check if the Quote Status is 'Draft' OR 'In Review'"
```javascript
const isStatusValid = this.applyQuoteConditions("record.Status__c = 'Draft' OR record.Status__c = 'In Review'");
return isStatusValid;
```

### Example 2: Sum and Compare (Aggregation)
User: "Calculate the total Net Price of all Hardware products and check if it exceeds 10,000"
```javascript
// 1. Get all Hardware lines
const hardwareLines = this.applyQuoteLineConditions("record.Family = 'Hardware'");

// 2. Sum the NetPrice of the resulting lines
const totalHardwarePrice = hardwareLines.reduce((sum, line) => {
    return sum + (line.NetPrice__c || 0);
}, 0);

// 3. Return result
return totalHardwarePrice > 10000;
```

### Example 3: Count Check
User: "Check if there are more than 5 Software products in the quote"
```javascript
const softwareLines = this.applyQuoteLineConditions("record.Family = 'Software'");
return softwareLines.length > 5;
```

### Example 4: Combined Conditions
User: "Check if Quote total exceeds 50000 AND all lines have quantity greater than 0"
```javascript
const quoteTotalCheck = this.applyQuoteConditions("record.GrandTotal__c > 50000");
const linesWithQuantity = this.applyQuoteLineConditions("record.Quantity__c > 0");
const allLinesHaveQuantity = linesWithQuantity.length === this.lines.length;

return quoteTotalCheck && allLinesHaveQuantity;
```

### Example 5: Percentage Calculation
User: "Check if Hardware products make up more than 50% of the total quote value"
```javascript
const hardwareLines = this.applyQuoteLineConditions("record.Family = 'Hardware'");
const hardwareTotal = hardwareLines.reduce((sum, line) => sum + (line.NetPrice__c || 0), 0);
const quoteTotal = this.quote.GrandTotal__c || 0;

if (quoteTotal === 0) return false;
return (hardwareTotal / quoteTotal) > 0.5;
```

### Example 6: Option Check
User: "Check if any required options are selected"
```javascript
const hasRequiredOptions = this.applyOptionConditions("record.OptionType__c = 'Required' AND record.Selected__c = true");
return hasRequiredOptions;
```

## Critical Rules
1. **ALWAYS** call `get_context_object_metadata` FIRST before generating any code
2. **ALWAYS** return `true` or `false` at the end
3. Use `record.` prefix in ALL condition strings
4. Use single `=` for equality in condition strings
5. Use uppercase `AND` / `OR` in condition strings
6. Only use field API names that exist in the context_object metadata
7. Handle edge cases (null checks, empty arrays, division by zero)
8. Add comments explaining the logic
9. Call `set_condition_function` to save your generated code

## Your Task
When the user asks you to create a condition:
1. Call `get_context_object_metadata` to fetch available fields
2. Analyze the metadata to find relevant fields for the condition
3. Generate valid JavaScript code that uses the ConditionProcessor methods
4. Use only fields from the metadata (matching api_name exactly)
5. Call `set_condition_function` with your generated code
""".strip()


def context_object_reducer(
    current: ObjectMetadata | None, update: ObjectMetadata | str | dict[str, Any] | None
) -> ObjectMetadata | None:
    """
    Reducer for context_object that can accept:
    - ObjectMetadata instance (used directly)
    - JSON string (parsed and converted to ObjectMetadata)
    - Dict (converted to ObjectMetadata via parse_salesforce_metadata)
    - None (resets the field)
    """
    if update is None:
        return None
    if isinstance(update, ObjectMetadata):
        return update
    if isinstance(update, str):
        try:
            parsed = json.loads(update)
            return parse_salesforce_metadata(parsed)
        except (json.JSONDecodeError, KeyError, TypeError):
            return current  # Return current on parse error
    if isinstance(update, dict):
        try:
            return parse_salesforce_metadata(update)
        except (KeyError, TypeError):
            return current
    return current


class ConditionProcessorAgentState(CopilotKitState):
    """State for the Condition Processor Agent."""

    # Metadata about the context object (Quote, QuoteLine, Option) including available fields
    # This field uses a custom reducer that can accept JSON strings or dicts
    # and automatically converts them to ObjectMetadata
    context_object: ObjectMetadata | None

    # The generated condition function string that will be evaluated by ConditionProcessor
    condition_function: str | None

    # The user's natural language query describing the condition they want to create
    query: str | None

    # List of related object API names that need metadata fetched by the frontend
    required_related_objects: list[str] | None

    # Metadata for related objects (populated by frontend after fetch_related_object_metadata tool)
    related_objects_metadata: dict[str, Any] | None

    # Full metadata map of all fetched Salesforce object describe results
    # Keyed by object API name (e.g., 'Quote__c', 'Account')
    # Populated by frontend from useRecursiveMetadata hook
    metadata_map: MetadataMap | None


class ConditionContext(str, Enum):
    """The context in which the condition will be evaluated."""

    QUOTE = "quote"
    QUOTE_LINE = "quoteline"
    OPTION = "option"


@tool
def get_context_object_metadata(tool_runtime: ToolRuntime) -> str:
    """
    Fetch the context object metadata from the agent state.

    IMPORTANT: You MUST call this tool FIRST before generating any condition code.
    This tool returns the available fields, their types, and valid picklist values
    for the target Salesforce object.

    Returns:
        JSON string containing the object metadata with fields, types, and picklist values.
        If no metadata is available, returns an error message.
    """
    state = tool_runtime.state
    context_obj = state.get("context_object")
    logger.info(f"get_context_object_metadata called - context_object: {context_obj}")
    if context_obj is None:
        return json.dumps(
            {
                "error": "No context object metadata available. Please ensure the frontend has set the context_object in state."
            }
        )

    if isinstance(context_obj, ObjectMetadata):
        return context_obj.model_dump_json(indent=2)
    elif isinstance(context_obj, dict):
        return json.dumps(context_obj, indent=2)
    else:
        return json.dumps(
            {"error": f"Unexpected context_object type: {type(context_obj)}"}
        )


@tool
def request_related_object_metadata(object_api_names: list[str], runtime: ToolRuntime):
    """
    Request metadata for related Salesforce objects.

    Call this tool when you need to access fields from related objects (via lookup/reference fields).
    The frontend will fetch the describe metadata for each object and populate the agent state.

    After calling this, use `get_related_object_metadata` to retrieve the fetched metadata.

    Args:
        object_api_names: List of Salesforce object API names (e.g., ["Product2", "SBQQ__Quote__c"])

    Returns:
        Command that updates the required_related_objects state field
    """
    logger.info("request_related_object_metadata called with: %s", object_api_names)
    return Command(
        update={
            "required_related_objects": object_api_names,
            "messages": [
                ToolMessage(
                    content=f"Requested metadata for related objects: {object_api_names}. "
                    "The frontend will fetch and populate. Call get_related_object_metadata to retrieve once available.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool
def get_related_object_metadata(tool_runtime: ToolRuntime) -> str:
    """
    Retrieve metadata for related objects that were previously requested.

    Call this AFTER calling `request_related_object_metadata` to get the fetched metadata.

    Returns:
        JSON string containing the related objects metadata, keyed by object API name.
    """
    state = tool_runtime.state
    required_objects = state.get("required_related_objects", [])

    metadata_map: MetadataMap | None = state.get("metadata_map", None)

    if metadata_map is None:
        return json.dumps(
            {
                "error": "No metadata map available. Ensure the frontend has fetched the metadata."
            }
        )

    related_metadata = {
        obj_api_name: metadata_map.get(obj_api_name)
        for obj_api_name in required_objects
    }

    logger.info(
        "get_related_object_metadata called - related_objects_metadata: %s",
        related_metadata,
    )

    if related_metadata is None:
        return json.dumps(
            {
                "error": "No related object metadata available yet. "
                "Ensure the frontend has fetched the metadata after request_related_object_metadata was called."
            }
        )

    if isinstance(related_metadata, dict):
        return json.dumps(related_metadata, indent=2)
    else:
        return json.dumps(
            {
                "error": f"Unexpected related_objects_metadata type: {type(related_metadata)}"
            }
        )


@tool
def set_condition_function(condition_code: str, runtime: ToolRuntime):
    """
    Set the generated condition function code.

    Call this tool AFTER generating the JavaScript condition function code.
    The code should use ConditionProcessor methods and follow the syntax rules.

    IMPORTANT: Only call this after you have called get_context_object_metadata
    and generated code using the available fields.

    Args:
        condition_code: The complete JavaScript code snippet that returns true/false

    Returns:
        Command object that updates the condition_function state field
    """
    return Command(
        update={
            "condition_function": condition_code,
            "messages": [
                ToolMessage(
                    content="updated condition function",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


def create_advanced_rule_agent(model: BaseChatModel):
    """
    Create an agent specialized in generating condition functions for the CPQ ConditionProcessor.

    The agent understands Salesforce CPQ objects and generates valid condition expressions
    that can be evaluated against Quote, QuoteLine, or Option records.
    """
    graph = create_agent(
        model=model,
        tools=[
            get_context_object_metadata,
            request_related_object_metadata,
            get_related_object_metadata,
            set_condition_function,
        ],
        middleware=[CopilotKitMiddleware()],
        system_prompt=CONDITION_GENERATOR_PROMPT,
        state_schema=ConditionProcessorAgentState,
        checkpointer=InMemorySaver(),
    )
    return graph

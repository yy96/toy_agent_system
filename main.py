"""
AI Agent System - Educational Toy Example

This code demonstrates a ReAct-style agent with reflection/revision capabilities.

Architecture Pattern: Hybrid Planner-Executor with Reflection

Key Components:
1. PLANNER: Breaks down user requests into structured plans
   - Can create steps of type: "tool", "write", "reflect"
   - Plans the sequence of actions needed

2. EXECUTOR: Executes plan steps sequentially
   - Executes "tool" steps: Calls tools and stores results
   - Executes "write" steps: Generates content using LLM
   - Executes "reflect" steps: Reviews output quality
   - Automatically triggers REVISER when reflection finds issues

3. REFLECTOR: Reviews output against success criteria
   - Can be planned as a step (planner decides when)
   - Returns list of issues found

4. REVISER: Fixes issues identified by reflector
   - NOT a plannable step - automatically triggered by reflection
   - Only runs if reflection finds issues

Design Note:
- Reflect is a "first-class" step type that the planner can include
- Revise is an "automatic" action triggered by reflection
- This hybrid approach gives planner control over when to reflect,
  while ensuring revision happens automatically when needed
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json
import os
import re
import sys

from openai import OpenAI
from dotenv import load_dotenv

# ----------------------------
# Configuration & Setup
# ----------------------------
load_dotenv()  # reads .env into environment variables

# Validate API key exists
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    print("ERROR: DEEPSEEK_API_KEY not found in environment variables.")
    print("Please create a .env file with: DEEPSEEK_API_KEY=your_key_here")
    sys.exit(1)

# Initialize OpenAI-compatible client (works with DeepSeek API)
try:
    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url="https://api.deepseek.com/v1",
    )
except Exception as e:
    print(f"ERROR: Failed to initialize API client: {e}")
    sys.exit(1)

# ----------------------------
# Model Configuration
# ----------------------------
# Different models can be used for different roles
# For learning purposes, we use the same model for all roles
PLANNER_MODEL = "deepseek-chat"  # Creates structured plans
EXECUTOR_MODEL = "deepseek-chat"  # Generates final answers
REFLECT_MODEL = "deepseek-chat"  # Reviews output quality
REVISE_MODEL = "deepseek-chat"  # Fixes identified issues


# ----------------------------
# Tool Backend (Simulated Database)
# ----------------------------
# In a real system, this would be an external API or database
# This is a simple in-memory database for educational purposes
PLACES_DB = [
    {
        "id": "p1",
        "name": "Veggie Grill",
        "price": "$",
        "tags": ["vegetarian", "fast-casual"],
        "snippet": "Vegetarian fast casual bowls and burgers. Budget-friendly.",
    },
    {
        "id": "p2",
        "name": "Budget Bites Cafe",
        "price": "$",
        "tags": ["vegetarian options", "lunch specials"],
        "snippet": "Cheap lunch specials with multiple vegetarian options.",
    },
    {
        "id": "p3",
        "name": "Green Leaf Deli",
        "price": "$$",
        "tags": ["veg-friendly", "sandwiches"],
        "snippet": "Sandwiches and salads; several veg-friendly choices.",
    },
    {
        "id": "p4",
        "name": "Steak Palace",
        "price": "$$$",
        "tags": ["steakhouse"],
        "snippet": "Premium steaks. Not focused on vegetarian options.",
    },
    {
        "id": "p5",
        "name": "Tofu Corner",
        "price": "$",
        "tags": ["vegetarian", "tofu", "noodles"],
        "snippet": "Tofu-centric menu. Lots of vegetarian noodle bowls.",
    },
]


def tool_search_places(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Tool: Search places in the database

    This is an example of a tool that the agent can call.
    Tools allow the agent to interact with external systems or data.

    Args:
        query: Search query string
        k: Maximum number of results to return

    Returns:
        List of matching place dictionaries
    """
    q = query.lower()
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for item in PLACES_DB:
        text = (
            item["name"] + " " + " ".join(item["tags"]) + " " + item["snippet"]
        ).lower()
        score = sum(1 for tok in re.findall(r"\w+", q) if tok in text)
        if score > 0:
            scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored[:k]]


# ----------------------------
# Data Structures: Plan Schema
# ----------------------------
# These dataclasses define the structure of plans and execution state


@dataclass
class PlanStep:
    """
    A single step in an agent's plan.

    Types:
    - "tool": Execute a tool (e.g., search_places)
    - "write": Generate content using LLM
    - "reflect": Review the draft against success criteria
    """

    id: str
    type: str  # "tool" | "write" | "reflect"
    tool_name: Optional[str] = None  # Only for type="tool"
    tool_args: Optional[Dict[str, Any]] = None  # Only for type="tool"
    instruction: Optional[str] = None  # Additional guidance
    save_as: Optional[str] = None  # Where to store results


@dataclass
class Plan:
    """
    A complete plan created by the PLANNER.

    Contains:
    - goal: What the agent is trying to achieve
    - steps: Ordered list of actions to take
    - success_criteria: How to measure if the plan succeeded
    """

    goal: str
    steps: List[PlanStep]
    success_criteria: List[str]


@dataclass
class ExecState:
    """
    Execution state that tracks the agent's progress.

    This is the "memory" of the agent - it stores:
    - The original user request
    - The plan to execute
    - Observations from tool calls
    - The draft answer
    - Any issues or errors encountered
    """

    user_message: str
    plan: Optional[Plan] = None
    observations: Dict[str, Any] = field(default_factory=dict)  # Tool results
    draft: Optional[str] = None  # Generated answer
    issues: List[str] = field(default_factory=list)  # Problems found by reflector
    errors: List[str] = field(default_factory=list)  # Execution errors


# ----------------------------
# Tool Registry
# ----------------------------
# This registry defines all available tools that the agent can use.
# Each tool has: name, description, and argument schema.
# This makes it easy to add new tools and automatically inform the planner.

TOOL_REGISTRY = {
    "search_places": {
        "description": "Search for restaurants/places in the database. Returns matching places with details like name, price, tags, and description.",
        "args_schema": {
            "query": "string - Search query (e.g., 'cheap vegetarian lunch')",
            "k": "integer (optional, default=5) - Maximum number of results to return",
        },
        "example": {
            "tool_name": "search_places",
            "tool_args": {"query": "cheap vegetarian lunch", "k": 5},
        },
    }
}

# ----------------------------
# Safety Guardrails
# ----------------------------
# These limits prevent the agent from:
# - Calling unauthorized tools (security)
# - Creating overly complex plans (efficiency)
# - Making too many API calls (cost control)
ALLOWED_TOOLS = set(TOOL_REGISTRY.keys())  # Automatically derived from registry
MAX_STEPS = 8  # Maximum plan steps
MAX_TOOL_CALLS = 4  # Maximum tool invocations


# ----------------------------
# Prompt Generation
# ----------------------------
def build_tools_description() -> str:
    """
    Build a description of available tools for the planner prompt.
    This makes the planner aware of what tools it can use.
    """
    if not TOOL_REGISTRY:
        return "No tools are currently available."

    lines = ["Available tools:"]
    for tool_name, tool_info in TOOL_REGISTRY.items():
        lines.append(f"\n- {tool_name}:")
        lines.append(f"  Description: {tool_info['description']}")
        lines.append(f"  Arguments:")
        for arg_name, arg_desc in tool_info["args_schema"].items():
            lines.append(f"    - {arg_name}: {arg_desc}")
        lines.append(f"  Example: {json.dumps(tool_info['example'], indent=2)}")

    return "\n".join(lines)


def build_planner_system_prompt() -> str:
    """
    Build the planner system prompt dynamically, including available tools.
    This ensures the planner always knows what tools are available.
    """
    tools_description = build_tools_description()

    # Build tool name list for schema
    tool_names = list(TOOL_REGISTRY.keys())
    tool_names_str = " | ".join([f'"{name}"' for name in tool_names])

    # Build example tool args (using first tool as example)
    example_tool = list(TOOL_REGISTRY.values())[0] if TOOL_REGISTRY else None
    example_snippet = ""
    if example_tool:
        example_snippet = f'Example: {json.dumps(example_tool["example"], indent=2)}'

    return f"""You are the PLANNER for a toy agent.
Create a short plan to answer the user's request using the available tool(s).

{tools_description}

Step Types:
You can create three types of steps:

1. "tool" - Execute a tool to gather information
   - Use this to call available tools (see above)
   - Requires: tool_name, tool_args
   - Example: Search for places, fetch data, etc.
   - Results are stored in observations for later use

2. "write" - Generate the final answer using LLM
   - Use this AFTER gathering data with tools
   - Uses observations from previous tool steps
   - Generates the user-facing response
   - Usually comes after tool steps

3. "reflect" - Review the generated answer
   - Use this AFTER a "write" step
   - Checks the draft against success_criteria
   - Returns list of issues (if any)
   - NOTE: If issues are found, revision happens AUTOMATICALLY
           (you don't need to plan a separate "revise" step)

Typical flow: tool → tool → write → reflect

You must output ONLY valid JSON (no markdown code blocks, no explanations, just the raw JSON) matching this schema:

{{
  "goal": string,
  "steps": [
    {{
      "id": string,
      "type": "tool" | "write" | "reflect",
      "tool_name": {tool_names_str} (only if type == "tool"),
      "tool_args": {{ /* Tool-specific arguments - see tool descriptions above */ }} (only if type == "tool"),
      "instruction": string (optional),
      "save_as": string (optional)
    }}
  ],
  "success_criteria": [string, ...]
}}

{example_snippet}

Constraints:
- Keep steps <= 6 whenever possible.
- Prefer 1–2 tool calls. Add more only if needed.
- Final answer should have exactly 3 recommendations if possible.
- Each recommendation must include a citation like (source: pX) where pX is an id from tool results.
- Prefer price $ or $$ and vegetarian / veg-friendly.
"""


# Generate the planner prompt with current tools
PLANNER_SYSTEM = build_planner_system_prompt()

EXECUTOR_SYSTEM = """
You are the EXECUTOR writer.
Use the user's request and the observations (tool results) to write the final answer.

Rules:
- Provide exactly 3 options if possible; otherwise fewer and say why.
- Each option must include: name, price, and a short justification using snippet evidence.
- Each option MUST include citation (source: <id>) using ids from tool results.
- Avoid clearly non-veg places (e.g., steakhouses) if alternatives exist.
Return only the answer text.
"""

REFLECT_SYSTEM = """
You are a strict reviewer.
Check the draft against success criteria and return ONLY raw JSON (no markdown, no explanations):
{ "issues": [string, ...] }
If no issues, return { "issues": [] }.
"""

REVISE_SYSTEM = """
You are a reviser.
Given the issues and observations, rewrite the answer to fix issues.
Return only the corrected answer text.
"""


# ----------------------------
# LLM Helper Functions
# ----------------------------
def chat_text(
    model: str, messages: List[Dict[str, str]], temperature: float = 0.2
) -> str:
    """
    Send a chat completion request to the LLM.

    This is the core interface for all LLM interactions in the agent.
    Different roles (planner, executor, etc.) use this same function.

    Args:
        model: Model identifier (e.g., "deepseek-chat")
        messages: List of message dicts with "role" and "content"
        temperature: Controls randomness (0.0 = deterministic, 1.0 = creative)

    Returns:
        The LLM's response text
    """
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        content = resp.choices[0].message.content
        if not content:
            raise ValueError("Empty response from LLM")
        return content.strip()
    except Exception as e:
        raise RuntimeError(f"LLM API call failed: {e}") from e


def parse_json_or_raise(text: str) -> Any:
    """
    Parse JSON from text, handling markdown code blocks.

    LLMs often return JSON wrapped in markdown code blocks like:
    ```json
    {...}
    ```

    This function strips those markers before parsing.
    """
    # Strip markdown code blocks if present
    text = text.strip()

    # Remove ```json or ``` markers
    if text.startswith("```"):
        # Find the first newline after the opening ```
        lines = text.split("\n")
        # Remove first line (```json or ```)
        if len(lines) > 1:
            lines = lines[1:]
        # Remove last line if it's just ```
        if len(lines) > 0 and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    # Try to parse the JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Expected JSON but got invalid JSON.\nError: {e}\nRaw:\n{text}"
        )


def validate_plan_schema(obj: Any) -> None:
    """
    Validate that the parsed JSON matches the Plan schema.

    This ensures the LLM output has the required structure before
    we try to create Plan objects. Provides clear error messages.
    """
    if not isinstance(obj, dict):
        raise ValueError(f"Plan must be a dictionary, got {type(obj).__name__}")

    # Check required fields
    required_fields = ["goal", "steps", "success_criteria"]
    missing = [field for field in required_fields if field not in obj]
    if missing:
        raise ValueError(f"Plan missing required fields: {missing}")

    # Validate field types
    if not isinstance(obj["goal"], str):
        raise ValueError(
            f"Plan 'goal' must be a string, got {type(obj['goal']).__name__}"
        )

    if not isinstance(obj["steps"], list):
        raise ValueError(
            f"Plan 'steps' must be a list, got {type(obj['steps']).__name__}"
        )

    if not isinstance(obj["success_criteria"], list):
        raise ValueError(
            f"Plan 'success_criteria' must be a list, got {type(obj['success_criteria']).__name__}"
        )

    # Validate each step
    for i, step in enumerate(obj["steps"]):
        if not isinstance(step, dict):
            raise ValueError(
                f"Step {i} must be a dictionary, got {type(step).__name__}"
            )

        if "id" not in step:
            raise ValueError(f"Step {i} missing required field: 'id'")
        if "type" not in step:
            raise ValueError(f"Step {i} missing required field: 'type'")

        if not isinstance(step["id"], str):
            raise ValueError(f"Step {i} 'id' must be a string")

        if step["type"] not in ["tool", "write", "reflect"]:
            raise ValueError(
                f"Step {i} 'type' must be 'tool', 'write', or 'reflect', got '{step['type']}'"
            )

        # Validate tool-specific fields
        if step["type"] == "tool":
            if "tool_name" not in step:
                raise ValueError(
                    f"Step {i} (type='tool') missing required field: 'tool_name'"
                )
            if "tool_args" not in step:
                raise ValueError(
                    f"Step {i} (type='tool') missing required field: 'tool_args'"
                )
            if not isinstance(step["tool_args"], dict):
                raise ValueError(f"Step {i} 'tool_args' must be a dictionary")


def validate_reflection_schema(obj: Any) -> None:
    """
    Validate that the parsed JSON matches the reflection schema.

    Reflection output should be: { "issues": [string, ...] }
    """
    if not isinstance(obj, dict):
        raise ValueError(f"Reflection must be a dictionary, got {type(obj).__name__}")

    if "issues" not in obj:
        raise ValueError("Reflection missing required field: 'issues'")

    if not isinstance(obj["issues"], list):
        raise ValueError(
            f"Reflection 'issues' must be a list, got {type(obj['issues']).__name__}"
        )

    # Validate that all issues are strings
    for i, issue in enumerate(obj["issues"]):
        if not isinstance(issue, str):
            raise ValueError(f"Issue {i} must be a string, got {type(issue).__name__}")


# ----------------------------
# Component 1: PLANNER
# ----------------------------
def make_plan(user_message: str, verbose: bool = False, max_retries: int = 2) -> Plan:
    """
    PLANNER: Creates a structured plan from a user request.

    The planner uses an LLM to break down the user's request into:
    - A clear goal
    - A sequence of steps (tool calls, writing, reflection)
    - Success criteria for evaluation

    This is the "thinking" phase of the agent.

    Error Handling:
    - If schema validation fails, retries up to max_retries times
    - Each retry includes the previous error in the prompt for better results
    - If all retries fail, raises RuntimeError with details
    """
    if verbose:
        print("\n[PLANNER] Creating plan...")

    last_error = None

    for attempt in range(max_retries + 1):  # 0 to max_retries (inclusive)
        if attempt > 0:
            if verbose:
                print(f"[PLANNER] Retry attempt {attempt}/{max_retries}...")

        try:
            # Build messages with error context if retrying
            messages = [
                {"role": "system", "content": PLANNER_SYSTEM},
                {"role": "user", "content": user_message},
            ]

            # Add error feedback on retry
            if attempt > 0 and last_error:
                # Provide correction feedback as a user message
                # This follows the natural conversation flow: user provides feedback
                error_feedback = (
                    f"Your previous response was invalid. Error: {last_error}\n"
                    f"Please ensure your JSON matches the exact schema required:\n"
                    f'{{"goal": string, "steps": [...], "success_criteria": [...]}}'
                )
                messages.append({"role": "user", "content": error_feedback})

            raw = chat_text(
                PLANNER_MODEL,
                messages,
                temperature=0.1,  # Low temperature for consistent planning
            )

            obj = parse_json_or_raise(raw)

            # Validate schema before creating objects
            validate_plan_schema(obj)

            # Create PlanStep objects (will raise if fields are wrong)
            try:
                steps = [PlanStep(**s) for s in obj["steps"]]
            except TypeError as e:
                raise ValueError(f"Invalid step structure: {e}") from e

            plan = Plan(
                goal=obj["goal"], steps=steps, success_criteria=obj["success_criteria"]
            )

            # Enforce guardrails
            if len(plan.steps) > MAX_STEPS:
                if verbose:
                    print(
                        f"[PLANNER] Truncating plan from {len(plan.steps)} to {MAX_STEPS} steps"
                    )
                plan.steps = plan.steps[:MAX_STEPS]

            if verbose:
                if attempt > 0:
                    print(
                        f"[PLANNER] Successfully created plan on attempt {attempt + 1}"
                    )
                print(f"[PLANNER] Created plan with {len(plan.steps)} steps")
                print(f"[PLANNER] Goal: {plan.goal}")

            return plan

        except (ValueError, json.JSONDecodeError, TypeError) as e:
            # Schema/parsing errors - can retry
            last_error = str(e)
            if attempt < max_retries:
                if verbose:
                    print(f"[PLANNER] Schema validation failed: {e}")
                    print(f"[PLANNER] Will retry...")
                continue
            else:
                # Final attempt failed
                raise RuntimeError(
                    f"Planning failed after {max_retries + 1} attempts. "
                    f"Last error: {e}\nRaw response: {raw if 'raw' in locals() else 'N/A'}"
                ) from e
        except Exception as e:
            # Other errors (API failures, etc.) - don't retry
            raise RuntimeError(f"Planning failed: {e}") from e


# ----------------------------
# Component 2: EXECUTOR
# ----------------------------
def execute_plan(state: ExecState, verbose: bool = False) -> ExecState:
    """
    EXECUTOR: Executes the plan step by step.

    The executor:
    1. Calls tools (e.g., search_places) and stores results
    2. Generates content using the EXECUTOR_MODEL
    3. Triggers reflection when needed

    This is the "acting" phase of the agent.
    """
    assert state.plan is not None
    tool_calls = 0

    if verbose:
        print(f"\n[EXECUTOR] Executing plan with {len(state.plan.steps)} steps...")

    for i, step in enumerate(state.plan.steps, 1):
        if verbose:
            print(
                f"\n[EXECUTOR] Step {i}/{len(state.plan.steps)}: {step.type} (id: {step.id})"
            )
        if step.type == "tool":
            # Security check: Only allow whitelisted tools
            if step.tool_name not in ALLOWED_TOOLS:
                state.errors.append(f"Disallowed tool: {step.tool_name}")
                if verbose:
                    print(f"[EXECUTOR] ERROR: Tool {step.tool_name} not allowed")
                break

            # Cost control: Limit number of tool calls
            tool_calls += 1
            if tool_calls > MAX_TOOL_CALLS:
                state.errors.append("Tool call limit exceeded")
                if verbose:
                    print(
                        f"[EXECUTOR] ERROR: Tool call limit ({MAX_TOOL_CALLS}) exceeded"
                    )
                break

            # Execute the tool
            args = step.tool_args or {}
            if verbose:
                print(f"[EXECUTOR] Calling tool: {step.tool_name} with args: {args}")

            if step.tool_name == "search_places":
                result = tool_search_places(
                    query=args.get("query", ""), k=int(args.get("k", 5))
                )
            else:
                result = {"error": "Unknown tool"}

            # Store results in observations (agent's memory)
            key = step.save_as or step.id
            state.observations[key] = result
            if verbose:
                print(
                    f"[EXECUTOR] Tool returned {len(result) if isinstance(result, list) else 1} result(s)"
                )

        elif step.type == "write":
            # Generate the final answer using observations from tools
            if verbose:
                print("[EXECUTOR] Generating answer from observations...")

            payload = {
                "user_message": state.user_message,
                "observations": state.observations,
                "instruction": step.instruction or "",
            }
            state.draft = chat_text(
                EXECUTOR_MODEL,
                [
                    {"role": "system", "content": EXECUTOR_SYSTEM},
                    {"role": "user", "content": json.dumps(payload)},
                ],
            )
            if verbose:
                print(f"[EXECUTOR] Generated draft ({len(state.draft)} chars)")

        elif step.type == "reflect":
            # Component 3: REFLECTOR - Review the draft against success criteria
            if not state.draft:
                state.issues = ["No draft to review."]
                if verbose:
                    print("[REFLECTOR] WARNING: No draft to review")
                continue

            if verbose:
                print("[REFLECTOR] Reviewing draft against success criteria...")

            payload = {
                "success_criteria": state.plan.success_criteria,
                "draft": state.draft,
                "observations": state.observations,
                "instruction": step.instruction or "",
            }

            # Retry logic for reflection (simpler - just 1 retry)
            reflection_retries = 1
            last_reflection_error = None

            for ref_attempt in range(reflection_retries + 1):
                try:
                    messages = [
                        {"role": "system", "content": REFLECT_SYSTEM},
                        {"role": "user", "content": json.dumps(payload)},
                    ]

                    if ref_attempt > 0 and last_reflection_error:
                        messages.append(
                            {
                                "role": "user",
                                "content": f'Previous response was invalid: {last_reflection_error}. Please return ONLY valid JSON: {{ "issues": [string, ...] }}',
                            }
                        )

                    raw = chat_text(
                        REFLECT_MODEL,
                        messages,
                        temperature=0.0,  # Deterministic for consistent evaluation
                    )
                    obj = parse_json_or_raise(raw)

                    # Validate reflection schema
                    validate_reflection_schema(obj)

                    state.issues = obj.get("issues", [])
                    break  # Success - exit retry loop

                except (ValueError, json.JSONDecodeError) as e:
                    last_reflection_error = str(e)
                    if ref_attempt < reflection_retries:
                        if verbose:
                            print(f"[REFLECTOR] Schema validation failed, retrying...")
                        continue
                    else:
                        # Final attempt failed - use empty issues and log error
                        if verbose:
                            print(
                                f"[REFLECTOR] Failed to parse reflection after {reflection_retries + 1} attempts: {e}"
                            )
                        state.issues = []
                        state.errors.append(f"Reflection parsing failed: {e}")
                        break

            if verbose:
                if state.issues:
                    print(
                        f"[REFLECTOR] Found {len(state.issues)} issue(s): {state.issues}"
                    )
                else:
                    print("[REFLECTOR] No issues found - draft meets success criteria")

            # Component 4: REVISER - Fix issues if any were found
            if state.issues:
                if verbose:
                    print("[REVISER] Revising draft to fix issues...")

                revise_payload = {
                    "issues": state.issues,
                    "draft": state.draft,
                    "observations": state.observations,
                }
                state.draft = chat_text(
                    REVISE_MODEL,
                    [
                        {"role": "system", "content": REVISE_SYSTEM},
                        {"role": "user", "content": json.dumps(revise_payload)},
                    ],
                    temperature=0.2,
                )
                if verbose:
                    print(f"[REVISER] Revised draft ({len(state.draft)} chars)")

        else:
            state.errors.append(f"Unknown step type: {step.type}")
            if verbose:
                print(f"[EXECUTOR] ERROR: Unknown step type: {step.type}")
            break

    if verbose:
        print(f"\n[EXECUTOR] Execution complete. Errors: {len(state.errors)}")

    return state


def run_agent(user_message: str, verbose: bool = False) -> ExecState:
    """
    Main agent orchestration function.

    Architecture: Hybrid Planner-Executor with Automatic Revision

    Flow:
    1. PLAN: Planner creates structured plan (may include reflect steps)
    2. EXECUTE: Executor runs plan steps sequentially
       - Executes tool/write/reflect steps as planned
       - Automatically triggers REVISER when reflection finds issues
    3. REFLECT: Can be planned as a step (planner decides when)
    4. REVISE: Always automatic (triggered by reflection, not planned)

    Note: This is a hybrid approach where:
    - Reflect is a plannable step (planner decides when)
    - Revise is automatic (always happens if reflection finds issues)

    Args:
        user_message: The user's request
        verbose: If True, print detailed execution logs

    Returns:
        ExecState containing the final result and execution details
    """
    if verbose:
        print("=" * 60)
        print("AGENT SYSTEM - Starting Execution")
        print("=" * 60)
        print(f"User Request: {user_message}")

    st = ExecState(user_message=user_message)

    try:
        st.plan = make_plan(user_message, verbose=verbose)
        st = execute_plan(st, verbose=verbose)
    except Exception as e:
        st.errors.append(f"Agent execution failed: {e}")
        if verbose:
            print(f"\n[ERROR] Agent failed: {e}")

    if verbose:
        print("\n" + "=" * 60)
        print("AGENT SYSTEM - Execution Complete")
        print("=" * 60)

    return st


if __name__ == "__main__":
    """
    Example usage of the agent system.

    Run with: python main.py
    """
    # Example query
    user_query = "Find 3 cheap vegetarian-friendly lunch spots."

    # Run the agent with verbose logging
    st = run_agent(user_query, verbose=True)

    # Print structured output
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    print("\n=== PLAN ===")
    if st.plan:
        print(
            json.dumps(
                {
                    "goal": st.plan.goal,
                    "steps": [s.__dict__ for s in st.plan.steps],
                    "success_criteria": st.plan.success_criteria,
                },
                indent=2,
            )
        )
    else:
        print("No plan created (planning failed)")

    print("\n=== ANSWER ===")
    if st.draft:
        print(st.draft)
    else:
        print("No answer generated")

    print("\n=== REFLECTION ISSUES ===")
    if st.issues:
        for issue in st.issues:
            print(f"  - {issue}")
    else:
        print("No issues found")

    print("\n=== ERRORS ===")
    if st.errors:
        for error in st.errors:
            print(f"  - {error}")
    else:
        print("No errors")

    print("\n" + "=" * 60)

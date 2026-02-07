# AI Agent System - Educational Toy Example

A simple, educational implementation of an AI agent system demonstrating the **Plan-Execute-Reflect-Revise (PERR)** pattern.

## 🎯 Learning Objectives

This code demonstrates the key components of an AI agent system:

1. **PLANNER**: Breaks down user requests into structured plans
2. **EXECUTOR**: Executes plan steps (tools + content generation)
3. **REFLECTOR**: Reviews output quality against success criteria
4. **REVISER**: Fixes issues identified by the reflector

## 🏗️ Architecture

```
User Request
    ↓
[PLANNER] Creates structured plan
    ↓
[EXECUTOR] Executes plan:
    - Calls tools (e.g., search_places)
    - Generates content
    - Triggers reflection
    ↓
[REFLECTOR] Reviews draft against success criteria
    ↓
[REVISER] Fixes issues (if any)
    ↓
Final Answer
```

## 🚀 Setup

1. **Create and activate virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API key:**
   - Create a `.env` file in the project root
   - Add your DeepSeek API key:
     ```
     DEEPSEEK_API_KEY=your_api_key_here
     ```
   - Get your API key from: https://platform.deepseek.com/

## 📖 Usage

Run the example:
```bash
python main.py
```

The agent will process the example query: "Find 3 cheap vegetarian-friendly lunch spots."

## 🔑 Key Concepts

### Plan Structure
- **Goal**: What the agent is trying to achieve
- **Steps**: Ordered actions (tool calls, writing, reflection)
- **Success Criteria**: How to measure success

### Execution State
The agent maintains state throughout execution:
- `user_message`: Original request
- `plan`: The structured plan
- `observations`: Results from tool calls
- `draft`: Generated answer
- `issues`: Problems found by reflector
- `errors`: Execution errors

### Safety Guardrails
- **Tool Whitelist**: Only allows specific tools
- **Step Limits**: Prevents overly complex plans
- **Call Limits**: Controls API usage and costs

## 🛠️ Tools

Currently supports one tool:
- `search_places(query, k)`: Searches a local database of restaurants

## 📝 Customization

You can modify:
- **Models**: Change `PLANNER_MODEL`, `EXECUTOR_MODEL`, etc.
- **Prompts**: Edit the system prompts to change behavior
- **Tools**: Add new tools to `ALLOWED_TOOLS` and implement them
- **Guardrails**: Adjust `MAX_STEPS` and `MAX_TOOL_CALLS`

## 🎓 Learning Path

1. **Start here**: Run the code and observe the execution flow
2. **Understand components**: Read the docstrings for each function
3. **Modify prompts**: Change system prompts to see different behaviors
4. **Add tools**: Implement new tools to expand capabilities
5. **Experiment**: Try different queries and observe how plans change

## 📚 Further Reading

This implements a simplified version of:
- **ReAct** (Reasoning + Acting) pattern
- **Reflection** mechanisms for self-improvement
- **Tool use** for external data access

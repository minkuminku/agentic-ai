"""
Module 3 · Demo 4 — Multi-step agent: a real loop, a second tool, and safety limits

Demo 3 ran the loop once, by hand. Here we turn it into a real `while`-style loop,
add a second tool (calculator), and hand the agent a task that needs BOTH tools in
sequence. Two things stop the loop: the model deciding it's done, and a hard
max-steps limit so it can never run forever.

Run:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...        # Windows: set ANTHROPIC_API_KEY=...
    python demo4_multi_step_agent.py

Note: model names + SDK versions change. If you get a model error, grab the current
model string from https://platform.claude.com/docs and pin your anthropic version.
"""

import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
MODEL = "claude-sonnet-5"       # check the docs for the current model string
MAX_STEPS = 5                   # the safety limit — the loop can never run forever


# --- Tool functions (the code the model never sees) -------------------------
def get_weather(city):
    fake = {"Tokyo": "Rain, 14°C", "Paris": "Sunny, 22°C"}
    return fake.get(city, f"No data for {city}.")


def calculator(expression):
    # DEMO ONLY. Never eval untrusted input in real code — use a real parser.
    return str(eval(expression))


# Dispatch table: map the tool NAME (what the model sends) -> the real function.
# Frameworks generalize exactly this lookup; adding a tool = adding one entry.
TOOLS = {
    "get_weather": get_weather,
    "calculator": calculator,
}


# --- Tool DEFINITIONS (only these descriptions reach the model) -------------
tools = [
    {
        "name": "get_weather",
        "description": (
            "Get the current weather for a city. "
            "Use whenever the user asks about weather or conditions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'Tokyo'"}
            },
            "required": ["city"],
        },
    },
    {
        "name": "calculator",
        "description": (
            "Evaluate a basic arithmetic expression, e.g. '18 * 1.8 + 32'. "
            "Use for any math the user needs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Arithmetic expression"}
            },
            "required": ["expression"],
        },
    },
]


def run_tool(name, args):
    """Look up the function the model named and run it (with a safe fallback)."""
    fn = TOOLS.get(name)
    if fn is None:
        return f"Unknown tool: {name}"
    try:
        return str(fn(**args))
    except Exception as e:
        return f"Error running {name}: {e}"


def main():
    # A task that needs BOTH tools in order: weather first, then convert the number.
    messages = [
        {
            "role": "user",
            "content": (
                "What's the temperature in Tokyo in Fahrenheit? "
                "Get the weather, then convert the number to Fahrenheit."
            ),
        }
    ]

    for step in range(MAX_STEPS):
        resp = client.messages.create(
            model=MODEL, max_tokens=500, tools=tools, messages=messages
        )
        messages.append({"role": "assistant", "content": resp.content})

        # STOP CONDITION: the model asked for no tool -> it's done.
        if resp.stop_reason != "tool_use":
            print("DONE →", resp.content[0].text)
            break

        # Otherwise, run EVERY tool the model asked for this turn.
        # (The model can request several at once — "parallel tool use".)
        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                print(f"  step {step + 1}: ACT     →", block.name, block.input)
                output = run_tool(block.name, block.input)
                print(f"  step {step + 1}: OBSERVE →", output)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    }
                )

        # tool_result blocks must come FIRST in the user message.
        messages.append({"role": "user", "content": tool_results})
    else:
        # The for-loop finished without `break` -> we hit the safety limit.
        print("Stopped: hit the max step limit.")


if __name__ == "__main__":
    main()

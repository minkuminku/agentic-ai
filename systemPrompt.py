"""

Same loop as Previous Demo. Same tools. Same model. The ONLY thing we add is a system
prompt — the agent's "job description" — and behavior changes: it follows rules,
uses the tools we tell it to, and formats its answer the way we ask.

To make the change obvious, main() runs the SAME task twice:
    1) with NO system prompt   (baseline behavior)
    2) WITH a system prompt    (shaped behavior)
...and prints each tool-call trace so you can see the difference on screen.

Run:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...        # Windows: set ANTHROPIC_API_KEY=...
    python demo5_system_prompt.py

Note: model names + SDK versions change. If you get a model error, grab the current
model string from https://platform.claude.com/docs and pin your anthropic version.

KEY DETAIL: with the Anthropic API the system prompt is a TOP-LEVEL `system=`
parameter (a string) — NOT a message with role "system". It sits at the top of the
context window on every pass, so it shapes every reply.
"""

import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
MODEL = "claude-sonnet-5"       # check the docs for the current model string
MAX_STEPS = 5                   # safety limit — the loop can never run forever


# --- Tool functions (the code the model never sees) -------------------------
def get_weather(city):
    fake = {"Tokyo": "Rain, 14°C", "Paris": "Sunny, 22°C"}
    return fake.get(city, f"No data for {city}.")


def calculator(expression):
    # DEMO ONLY. Never eval untrusted input in real code — use a real parser.
    return str(eval(expression))


TOOLS = {"get_weather": get_weather, "calculator": calculator}


# --- Tool definitions (only these descriptions reach the model) -------------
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


# --- THE LEVER: the agent's job description ---------------------------------
# Role + rules + tool guidance + output format. Change this string and the whole
# agent behaves differently — no other code changes.
SYSTEM_PROMPT = """You are a concise, friendly travel assistant.

Rules:
- Always call get_weather before stating any weather or temperature. Never guess.
- Always use the calculator tool for ALL arithmetic, including unit conversions.
  Never do math in your head, even if it's easy.
- If a city's weather isn't available, say so plainly and don't invent numbers.

Format:
- Keep the final answer to one or two sentences.
- End every answer with a line starting with "Tip:" that gives one short travel tip."""


def run_tool(name, args):
    fn = TOOLS.get(name)
    if fn is None:
        return f"Unknown tool: {name}"
    try:
        return str(fn(**args))
    except Exception as e:
        return f"Error running {name}: {e}"


def run_agent(task, system=None, label=""):
    """Run the full multi-step loop. Pass `system` to shape behavior."""
    print(f"\n── {label} ──")
    messages = [{"role": "user", "content": task}]
    tools_used = []

    for step in range(MAX_STEPS):
        # Build kwargs; only include `system` when we actually have one.
        kwargs = dict(model=MODEL, max_tokens=500, tools=tools, messages=messages)
        if system:
            kwargs["system"] = system          # <-- top-level system parameter

        resp = client.messages.create(**kwargs)
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":     # stop condition: model is done
            print("FINAL →", resp.content[0].text)
            break

        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                tools_used.append(block.name)
                print(f"  ACT     → {block.name} {block.input}")
                output = run_tool(block.name, block.input)
                print(f"  OBSERVE → {output}")
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output}
                )
        messages.append({"role": "user", "content": tool_results})
    else:
        print("Stopped: hit the max step limit.")

    print("tools used:", tools_used or "none")


def main():
    task = "What's the temperature in New-Delhi in Fahrenheit?"

    # 1) Baseline: no system prompt. The model may answer directly, be verbose,
    #    or even do the °C→°F math itself instead of using the calculator.
    run_agent(task, system=None, label="WITHOUT system prompt")

    # 2) Shaped: same task, same tools — but now it must use the tools and
    #    follow the format we set. Watch the trace and the final answer change.
    run_agent(task, system=SYSTEM_PROMPT, label="WITH system prompt")


if __name__ == "__main__":
    main()

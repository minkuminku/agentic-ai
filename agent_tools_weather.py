

import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
MODEL = "claude-sonnet-5"       # check the docs for the current model string


# --- 1) The REAL tool function (the code the model never sees) ---------------
def get_weather(city):
    # A real version would call a weather API. Hardcoded here so the demo is
    # reproducible and offline — the point is the LOOP, not a real API.
    fake = {"Tokyo": "Rain, 14°C", "Paris": "Sunny, 22°C"}
    return fake.get(city, f"No data for {city}.")


# --- 2) The tool DEFINITION (only the description reaches the model) ---------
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
    }
]


def main():
    # --- 3) Start the conversation ------------------------------------------
    messages = [
        {"role": "user", "content": "What's the weather in Tokyo right now?"}
    ]

    # --- 4) First model call: it will ASK for the tool ----------------------
    resp = client.messages.create(
        model=MODEL, max_tokens=400, tools=tools, messages=messages
    )
    print("REASON  → stop_reason:", resp.stop_reason)

    # Record the model's turn (its tool request is now part of the conversation)
    messages.append({"role": "assistant", "content": resp.content})

    # --- 5) Find the tool call and RUN the real function (this is the runtime) 
    tool_call = next(b for b in resp.content if b.type == "tool_use")
    print("ACT     →", tool_call.name, tool_call.input)

    result = get_weather(**tool_call.input)   # WE run it — the model cannot
    print("OBSERVE →", result)

    # --- 6) Send the result back, matched to the request by id --------------
    #     tool_result must be the FIRST item in the content list.
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,   # matches the model's request
                    "content": result,
                }
            ],
        }
    )

    # --- 7) Second model call: now it can answer ----------------------------
    resp = client.messages.create(
        model=MODEL, max_tokens=400, tools=tools, messages=messages
    )
    print("FINAL   →", resp.content[0].text)


if __name__ == "__main__":
    main()

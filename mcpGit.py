"""
Module 4 · Demo 1 — Connect your agent to the REMOTE GitHub MCP server

Your Module 3 loop, unchanged — except the tools now come from GitHub's own
hosted MCP server, reached over HTTP with a Personal Access Token (PAT). The agent
discovers GitHub's tools at runtime and uses them to answer questions about a real,
public repository. Read-only, so nothing on GitHub can be modified.

WHAT YOU NEED
-------------
    pip install "mcp>=2,<3" anthropic
    export ANTHROPIC_API_KEY=sk-ant-...          # drives the agent loop
    export GITHUB_PAT=github_pat_...             # your GitHub Personal Access Token
        # Create at: github.com/settings/personal-access-tokens/new
        # Grant MINIMUM scopes (read-only repo access is plenty for this demo).

RUN
---
    python mcpGit.py

"""

import os
import asyncio

import anthropic
from mcp.client import ClientSession
from mcp.client.streamable_http import streamable_http_client, create_mcp_http_client

# ---- config ----------------------------------------------------------------
GITHUB_MCP_URL = "https://api.githubcopilot.com/mcp/"   # GitHub's hosted MCP server
MODEL = "claude-sonnet-5"                                # check docs for current model string
MAX_STEPS = 8                                            # safety limit (same idea as Demo 4)

# Point the agent at any PUBLIC repo. Keep it recognizable for the "wow".
TARGET = "owner=modelcontextprotocol, repo=servers"
QUESTION = (
    f"For the GitHub repo ({TARGET}): list the 3 most recently updated open issues "
    f"with their numbers and titles, then say in one sentence what the repo is for."
)

llm = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment


def mcp_tools_to_anthropic(mcp_tools):
    """MCP tool defs -> the shape the Messages API wants.
    Each MCP tool already carries name / description / input_schema (JSON Schema),
    so this is a small mapping — GitHub's server wrote the schemas for us.
    """
    return [
        {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
        for t in mcp_tools
    ]


def text_of(mcp_result):
    """Pull text out of an MCP CallToolResult. Its .content is a UNION of block
    types, so narrow by type before reading .text .
    """
    return "".join(
        c.text for c in mcp_result.content if getattr(c, "type", None) == "text"
    )


async def run_agent(client):
    # 1) DISCOVER — GitHub's server tells us its tools (we wrote none of these)
    listed = await client.list_tools()
    print(f"Discovered {len(listed.tools)} tools from GitHub's MCP server. A few:")
    for t in listed.tools[:8]:
        print(f"  • {t.name} — {(t.description or '').splitlines()[0][:70]}")
    print("  ...\n")

    anthropic_tools = mcp_tools_to_anthropic(listed.tools)   # 2) CONVERT

    # 3) RUN THE LOOP — identical to previous Demos, except call_tool hits GitHub's server
    messages = [{"role": "user", "content": QUESTION}]

    for step in range(MAX_STEPS):
        resp = llm.messages.create(
            model=MODEL, max_tokens=1000, tools=anthropic_tools, messages=messages
        )
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":                   # stop: model is done
            print("FINAL →", "".join(b.text for b in resp.content if b.type == "text"))
            return

        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                print(f"  ACT     → {block.name} {block.input}")
                result = await client.call_tool(block.name, block.input)   # <-- on GitHub's server
                observed = text_of(result)
                print(f"  OBSERVE → {observed[:120].strip()} ...")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": observed,
                    "is_error": result.is_error,
                })
        messages.append({"role": "user", "content": tool_results})
    else:
        print("Stopped: hit the max step limit.")


async def main():
    pat = os.environ["GITHUB_PAT"]   # your GitHub Personal Access Token

    # Build an HTTP client carrying the auth header. X-MCP-Readonly keeps this demo
    # safe: only read tools are exposed, so the agent can't modify anything on GitHub.
    http = create_mcp_http_client(headers={
        "Authorization": f"Bearer {pat}",
        "X-MCP-Readonly": "true",
    })

    # Connect to GitHub's REMOTE server over HTTP. The transport yields raw
    # (read, write) streams; wrap them in a ClientSession and initialize().
    async with streamable_http_client(GITHUB_MCP_URL, http_client=http) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()                       # MCP handshake
            info = session.server_info
            print("Connected to remote MCP server:",
                  getattr(info, "name", "github-mcp-server"), "\n")
            await run_agent(session)


if __name__ == "__main__":
    asyncio.run(main())

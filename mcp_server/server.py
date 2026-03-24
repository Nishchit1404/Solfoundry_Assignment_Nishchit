import json
import os
import asyncio

import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

BASE_URL = os.getenv("TICKETING_BASE_URL", "https://klaire-ticket-service.web.app/api/v1")

app = Server("local-ticketing-mcp")


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="list_issues",
            description="List issues from the local ticketing system with optional filters",
            inputSchema={
                "type": "object",
                "properties": {
                    "page_number":    {"type": "integer", "default": 1},
                    "page_size":      {"type": "integer", "default": 20, "maximum": 100},
                    "query_title":    {"type": "string",  "description": "Case-insensitive title search"},
                    "query_priority": {"type": "string",  "description": "Comma-separated: LOW,MEDIUM,HIGH,URGENT"},
                    "query_status":   {"type": "string",  "description": "Comma-separated: YET TO START,IN PROGRESS,DONE"},
                },
            },
        ),
        Tool(
            name="search_issues",
            description="Search issues by title keywords with optional priority and status filters",
            inputSchema={
                "type": "object",
                "properties": {
                    "query_title":    {"type": "string"},
                    "query_priority": {"type": "string"},
                    "query_status":   {"type": "string"},
                    "page_size":      {"type": "integer", "default": 20},
                },
                "required": ["query_title"],
            },
        ),
        Tool(
            name="get_issue",
            description="Retrieve a single issue by its UUID, including full description text",
            inputSchema={
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Issue UUID"},
                },
                "required": ["id"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    async with httpx.AsyncClient() as client:

        if name in ("list_issues", "search_issues"):
            params = {k: v for k, v in arguments.items() if v is not None}
            r = await client.get(f"{BASE_URL}/issues", params=params)
            r.raise_for_status()
            return [TextContent(type="text", text=json.dumps(r.json(), indent=2))]

        elif name == "get_issue":
            r = await client.get(f"{BASE_URL}/issues/{arguments['id']}")
            r.raise_for_status()
            return [TextContent(type="text", text=json.dumps(r.json(), indent=2))]

        else:
            raise ValueError(f"Unknown tool: {name}")


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())

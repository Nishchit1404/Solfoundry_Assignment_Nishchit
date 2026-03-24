import os
import json
from mcp import ClientSession
from mcp.client.sse import sse_client

COMPOSIO_API_KEY = os.getenv("COMPOSIO_API_KEY")
LINEAR_MCP_URL = f"https://mcp.composio.dev/linear?api_key={COMPOSIO_API_KEY}"


async def search_linear(query: str, limit: int = 10) -> list[dict]:
    """Search Linear for issues matching the query. Runs in parallel with local search."""
    async with sse_client(LINEAR_MCP_URL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "linear_search_issues",
                arguments={"query": query, "limit": limit},
            )
            raw = json.loads(result.content[0].text)
            return [
                {
                    "id": issue.get("id"),
                    "title": issue.get("title"),
                    "description": issue.get("description", ""),
                    "status": issue.get("state", {}).get("name", ""),
                    "priority": _normalize_priority(issue.get("priority", 0)),
                }
                for issue in raw.get("issues", {}).get("nodes", [])
            ]


def _normalize_priority(linear_priority: int) -> str:
    """Linear uses 0-4 integers. Map to local priority strings."""
    return {0: "LOW", 1: "URGENT", 2: "HIGH", 3: "MEDIUM", 4: "LOW"}.get(
        linear_priority, "MEDIUM"
    )

"""
Tests for the MCP server tool handlers (mcp_server/server.py).

Calls call_tool() directly — no MCP protocol overhead, no LLM needed.
Tests hit the real ticketing API to verify tool correctness end-to-end.
"""
import json
import pytest
from mcp_server.server import call_tool


class TestListIssuesTool:

    @pytest.mark.asyncio
    async def test_returns_text_content(self):
        result = await call_tool("list_issues", {"page_size": 5})
        assert len(result) == 1
        assert result[0].type == "text"

    @pytest.mark.asyncio
    async def test_response_has_data_field(self):
        result = await call_tool("list_issues", {"page_size": 5})
        body = json.loads(result[0].text)
        assert "data" in body
        assert isinstance(body["data"], list)

    @pytest.mark.asyncio
    async def test_page_size_respected(self):
        result = await call_tool("list_issues", {"page_size": 2})
        body = json.loads(result[0].text)
        assert len(body["data"]) <= 2

    @pytest.mark.asyncio
    async def test_status_filter(self):
        result = await call_tool(
            "list_issues", {"query_status": "IN PROGRESS", "page_size": 20}
        )
        body = json.loads(result[0].text)
        for issue in body["data"]:
            assert issue["status"] == "IN PROGRESS"


class TestSearchIssuesTool:

    @pytest.mark.asyncio
    async def test_returns_results_for_known_keyword(self):
        result = await call_tool("search_issues", {"query_title": "login"})
        body = json.loads(result[0].text)
        assert "data" in body

    @pytest.mark.asyncio
    async def test_each_result_has_required_fields(self):
        result = await call_tool("search_issues", {"query_title": "payment"})
        body = json.loads(result[0].text)
        for issue in body["data"]:
            assert "id" in issue
            assert "title" in issue
            assert "status" in issue
            assert "priority" in issue


class TestGetIssueTool:

    @pytest.mark.asyncio
    async def test_get_issue_returns_correct_id(self):
        """Fetch a live ID from the list, then get it — verifies round-trip."""
        list_result = await call_tool("list_issues", {"page_size": 1})
        issues = json.loads(list_result[0].text)["data"]
        if not issues:
            pytest.skip("No issues available in ticketing API")
        live_id = issues[0]["id"]

        result = await call_tool("get_issue", {"id": live_id})
        body = json.loads(result[0].text)
        assert body["id"] == live_id

    @pytest.mark.asyncio
    async def test_get_issue_has_all_fields(self):
        """Retrieved issue must have all required fields."""
        list_result = await call_tool("list_issues", {"page_size": 1})
        issues = json.loads(list_result[0].text)["data"]
        if not issues:
            pytest.skip("No issues available in ticketing API")
        live_id = issues[0]["id"]

        result = await call_tool("get_issue", {"id": live_id})
        body = json.loads(result[0].text)
        for field in ("id", "title", "description", "priority", "status", "due_date"):
            assert field in body

    @pytest.mark.asyncio
    async def test_unknown_tool_raises(self):
        with pytest.raises((ValueError, Exception)):
            await call_tool("nonexistent_tool", {})

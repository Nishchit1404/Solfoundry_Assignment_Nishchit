import os
import httpx

BASE_URL = os.getenv("TICKETING_BASE_URL", "https://klaire-ticket-service.web.app/api/v1")


async def list_issues(
    page_number: int = 1,
    page_size: int = 20,
    query_title: str = "",
    query_priority: str = "",
    query_status: str = "",
) -> dict:
    params: dict = {"page_number": page_number, "page_size": page_size}
    if query_title:
        params["query_title"] = query_title
    if query_priority:
        params["query_priority"] = query_priority
    if query_status:
        params["query_status"] = query_status

    async with httpx.AsyncClient() as client:
        r = await client.get(f"{BASE_URL}/issues", params=params)
        r.raise_for_status()
        return r.json()


async def get_issue(issue_id: str) -> dict:
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{BASE_URL}/issues/{issue_id}")
        r.raise_for_status()
        return r.json()


async def search_issues(
    query_title: str,
    query_priority: str = "",
    query_status: str = "",
    page_size: int = 20,
    page_number: int = 1,
) -> list[dict]:
    params: dict = {"page_size": page_size, "page_number": page_number, "query_title": query_title}
    if query_priority:
        params["query_priority"] = query_priority
    if query_status:
        params["query_status"] = query_status

    async with httpx.AsyncClient() as client:
        r = await client.get(f"{BASE_URL}/issues", params=params)
        r.raise_for_status()
        return r.json().get("data", [])




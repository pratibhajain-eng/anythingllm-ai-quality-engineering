import os
from pathlib import Path

import httpx
from dotenv import load_dotenv


def test_list_workspaces() -> None:
    """Verify that the configured API key can list AnythingLLM workspaces."""
    repository_root = Path(__file__).resolve().parents[2]
    load_dotenv(repository_root / ".env")

    base_url = os.getenv("ANYTHINGLLM_BASE_URL")
    api_key = os.getenv("ANYTHINGLLM_API_KEY")
    assert base_url, "ANYTHINGLLM_BASE_URL is not configured"
    assert api_key, "ANYTHINGLLM_API_KEY is not configured"

    response = httpx.get(
        f"{base_url.rstrip('/')}/api/v1/workspaces",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10.0,
    )

    assert response.status_code == 200

    payload = response.json()
    assert isinstance(payload, dict)
    assert isinstance(payload.get("workspaces"), list)

    for workspace in payload["workspaces"]:
        assert isinstance(workspace, dict)
        assert isinstance(workspace.get("id"), int)
        assert isinstance(workspace.get("name"), str)
        assert isinstance(workspace.get("slug"), str)

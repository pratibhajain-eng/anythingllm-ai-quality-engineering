import os
from pathlib import Path

from dotenv import load_dotenv

from framework.clients.anythingllm_client import AnythingLLMClient


def test_list_workspaces() -> None:
    """Verify that the configured API key can list AnythingLLM workspaces."""
    repository_root = Path(__file__).resolve().parents[2]
    load_dotenv(repository_root / ".env")

    base_url = os.getenv("ANYTHINGLLM_BASE_URL")
    api_key = os.getenv("ANYTHINGLLM_API_KEY")
    assert base_url, "ANYTHINGLLM_BASE_URL is not configured"
    assert api_key, "ANYTHINGLLM_API_KEY is not configured"

    with AnythingLLMClient(base_url, api_key) as client:
        workspaces = client.list_workspaces()

    assert isinstance(workspaces, list)
    for workspace in workspaces:
        assert isinstance(workspace, dict)
        assert isinstance(workspace.get("id"), int)
        assert isinstance(workspace.get("name"), str)
        assert isinstance(workspace.get("slug"), str)

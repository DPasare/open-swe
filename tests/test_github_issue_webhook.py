from __future__ import annotations

import asyncio
import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from agent import webapp
from agent.utils import github_comments

_TEST_WEBHOOK_SECRET = "test-secret-for-webhook"
_TEST_REPO_OWNER = "example-owner"
_TEST_REPO_NAME = "example-repo"
_TEST_REPO_CONFIG = {"owner": _TEST_REPO_OWNER, "name": _TEST_REPO_NAME}
_TEST_REPO_FULL_NAME = f"{_TEST_REPO_OWNER}/{_TEST_REPO_NAME}"
_LOCAL_REPO_OWNER = "local-owner"
_LOCAL_REPO_NAME = "sample-service"
_LOCAL_REPO_CONFIG = {"owner": _LOCAL_REPO_OWNER, "name": _LOCAL_REPO_NAME}
_LOCAL_REPO_FULL_NAME = f"{_LOCAL_REPO_OWNER}/{_LOCAL_REPO_NAME}"
_TEST_GITHUB_LOGIN = "octocat"
_LOCAL_GITHUB_LOGIN = "local-user"


def _sign_body(body: bytes, secret: str = _TEST_WEBHOOK_SECRET) -> str:
    """Compute the X-Hub-Signature-256 header value for raw bytes."""
    sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return f"sha256={sig}"


def _post_github_webhook(client: TestClient, event_type: str, payload: dict) -> object:
    """Send a signed GitHub webhook POST request."""
    body = json.dumps(payload, separators=(",", ":")).encode()
    return client.post(
        "/webhooks/github",
        content=body,
        headers={
            "X-GitHub-Event": event_type,
            "X-Hub-Signature-256": _sign_body(body),
            "Content-Type": "application/json",
        },
    )


def test_generate_thread_id_from_github_issue_is_deterministic() -> None:
    first = webapp.generate_thread_id_from_github_issue("12345")
    second = webapp.generate_thread_id_from_github_issue("12345")

    assert first == second
    assert len(first) == 36


def test_build_github_issue_prompt_includes_issue_context(monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_TYPE", "langsmith")

    prompt = webapp.build_github_issue_prompt(
        _TEST_REPO_CONFIG,
        42,
        "12345",
        "Fix the flaky test",
        "The test is failing intermittently.",
        [{"author": "octocat", "body": "Please take a look", "created_at": "2026-03-09T00:00:00Z"}],
        github_login="octocat",
    )

    assert "Fix the flaky test" in prompt
    assert "The test is failing intermittently." in prompt
    assert "Please take a look" in prompt
    assert f"GH_TOKEN=dummy gh issue comment 42 --repo {_TEST_REPO_FULL_NAME}" in prompt
    assert "--body-file github-issue-42-response.md" in prompt
    assert f"The target repository is `{_TEST_REPO_FULL_NAME}`" in prompt
    assert "analyze that directory only" in prompt


def test_build_github_issue_prompt_uses_local_gh_comment_instruction(monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_TYPE", "local")

    prompt = webapp.build_github_issue_prompt(
        _LOCAL_REPO_CONFIG,
        42,
        "12345",
        "Analyze technologies",
        "Do not modify code.",
        [],
        github_login=_LOCAL_GITHUB_LOGIN,
    )

    assert f"gh issue comment 42 --repo {_LOCAL_REPO_FULL_NAME} --body-file github-issue-42-response.md" in prompt
    assert 'inline `--body "..."`' in prompt
    assert "Do not use shell here-documents" in prompt
    assert "Only finish after the comment command succeeds" in prompt
    assert "GH_TOKEN=dummy" not in prompt
    assert "configured in the environment" in prompt
    assert f"The target repository is `{_LOCAL_REPO_FULL_NAME}`" in prompt
    assert f"If a `{_LOCAL_REPO_NAME}` directory exists" in prompt
    assert "Do not analyze the Open SWE application repository" in prompt


def test_target_repository_instruction_is_repo_scoped() -> None:
    instruction = webapp._target_repository_instruction(  # noqa: SLF001
        _LOCAL_REPO_CONFIG
    )

    assert f"The target repository is `{_LOCAL_REPO_FULL_NAME}`" in instruction
    assert f"If a `{_LOCAL_REPO_NAME}` directory exists" in instruction
    assert "analyze that directory only" in instruction
    assert "Do not infer the target from the current working directory" in instruction
    assert "Do not analyze the Open SWE application repository" in instruction


def test_build_github_issue_followup_prompt_includes_remote_comment_instruction(monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_TYPE", "langsmith")

    prompt = webapp.build_github_issue_followup_prompt("bracesproul", "Please handle this", 42)

    assert "**bracesproul:**\nPlease handle this" in prompt
    assert "GH_TOKEN=dummy gh issue comment 42 --body-file github-issue-42-response.md" in prompt
    assert "## Repository" not in prompt
    assert "## Title" not in prompt


def test_build_github_issue_followup_prompt_uses_local_gh_instruction(monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_TYPE", "local")

    prompt = webapp.build_github_issue_followup_prompt(
        _LOCAL_GITHUB_LOGIN,
        "@openswe please handle this",
        42,
    )

    assert f"**{_LOCAL_GITHUB_LOGIN}:**" in prompt
    assert "@openswe please handle this" in prompt
    assert "gh issue comment 42 --body-file github-issue-42-response.md" in prompt
    assert 'inline `--body "..."`' in prompt
    assert "GH_TOKEN=dummy" not in prompt
    assert "configured in the environment" in prompt


def test_build_github_issue_update_prompt_includes_comment_instruction(monkeypatch) -> None:
    monkeypatch.setenv("SANDBOX_TYPE", "langsmith")

    prompt = webapp.build_github_issue_update_prompt(
        "octocat",
        "Updated title",
        "Updated body",
        42,
        _TEST_REPO_CONFIG,
    )

    assert "**octocat:** updated the GitHub issue title/body." in prompt
    assert "Title: Updated title" in prompt
    assert "Description:" in prompt
    assert "Updated body" in prompt
    assert f"GH_TOKEN=dummy gh issue comment 42 --repo {_TEST_REPO_FULL_NAME}" in prompt
    assert "--body-file github-issue-42-response.md" in prompt


def test_github_webhook_accepts_issue_events(monkeypatch) -> None:
    called: dict[str, object] = {}

    async def fake_process_github_issue(payload: dict[str, object], event_type: str) -> None:
        called["payload"] = payload
        called["event_type"] = event_type

    monkeypatch.setattr(webapp, "process_github_issue", fake_process_github_issue)
    monkeypatch.setattr(webapp, "GITHUB_WEBHOOK_SECRET", _TEST_WEBHOOK_SECRET)

    client = TestClient(webapp.app)
    response = _post_github_webhook(
        client,
        "issues",
        {
            "action": "opened",
            "issue": {
                "id": 12345,
                "number": 42,
                "title": "@openswe fix the flaky test",
                "body": "The test is failing intermittently.",
            },
            "repository": {"owner": {"login": _TEST_REPO_OWNER}, "name": _TEST_REPO_NAME},
            "sender": {"login": "octocat"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "accepted"
    assert called["event_type"] == "issues"


def test_github_webhook_accepts_alternate_agent_issue_tag(monkeypatch) -> None:
    called: dict[str, object] = {}

    async def fake_process_github_issue(payload: dict[str, object], event_type: str) -> None:
        called["payload"] = payload
        called["event_type"] = event_type

    monkeypatch.setattr(webapp, "process_github_issue", fake_process_github_issue)
    monkeypatch.setattr(webapp, "GITHUB_WEBHOOK_SECRET", _TEST_WEBHOOK_SECRET)

    client = TestClient(webapp.app)
    response = _post_github_webhook(
        client,
        "issues",
        {
            "action": "opened",
            "issue": {
                "id": 12345,
                "number": 42,
                "title": "@openswe-dev inspect the checkout flow",
                "body": "Do not modify code.",
            },
            "repository": {"owner": {"login": _TEST_REPO_OWNER}, "name": _TEST_REPO_NAME},
            "sender": {"login": "octocat"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "accepted"
    assert called["event_type"] == "issues"


def test_github_webhook_ignores_issue_events_without_body_or_title_change(monkeypatch) -> None:
    called = False

    async def fake_process_github_issue(payload: dict[str, object], event_type: str) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(webapp, "process_github_issue", fake_process_github_issue)
    monkeypatch.setattr(webapp, "GITHUB_WEBHOOK_SECRET", _TEST_WEBHOOK_SECRET)

    client = TestClient(webapp.app)
    response = _post_github_webhook(
        client,
        "issues",
        {
            "action": "edited",
            "changes": {"labels": {"from": []}},
            "issue": {
                "id": 12345,
                "number": 42,
                "title": "@openswe fix the flaky test",
                "body": "The test is failing intermittently.",
            },
            "repository": {"owner": {"login": _TEST_REPO_OWNER}, "name": _TEST_REPO_NAME},
            "sender": {"login": "octocat"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ignored"
    assert called is False


def test_github_webhook_accepts_issue_comment_events(monkeypatch) -> None:
    called: dict[str, object] = {}

    async def fake_process_github_issue(payload: dict[str, object], event_type: str) -> None:
        called["payload"] = payload
        called["event_type"] = event_type

    monkeypatch.setattr(webapp, "process_github_issue", fake_process_github_issue)
    monkeypatch.setattr(webapp, "GITHUB_WEBHOOK_SECRET", _TEST_WEBHOOK_SECRET)

    client = TestClient(webapp.app)
    response = _post_github_webhook(
        client,
        "issue_comment",
        {
            "issue": {"id": 12345, "number": 42, "title": "Fix the flaky test"},
            "comment": {"body": "@openswe please handle this"},
            "repository": {"owner": {"login": _TEST_REPO_OWNER}, "name": _TEST_REPO_NAME},
            "sender": {"login": "octocat"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "accepted"
    assert called["event_type"] == "issue_comment"


def test_github_webhook_accepts_alternate_agent_issue_comment_tag(monkeypatch) -> None:
    called: dict[str, object] = {}

    async def fake_process_github_issue(payload: dict[str, object], event_type: str) -> None:
        called["payload"] = payload
        called["event_type"] = event_type

    monkeypatch.setattr(webapp, "process_github_issue", fake_process_github_issue)
    monkeypatch.setattr(webapp, "GITHUB_WEBHOOK_SECRET", _TEST_WEBHOOK_SECRET)

    client = TestClient(webapp.app)
    response = _post_github_webhook(
        client,
        "issue_comment",
        {
            "issue": {"id": 12345, "number": 42, "title": "Inspect checkout"},
            "comment": {"body": "@openswe-dev please inspect this"},
            "repository": {"owner": {"login": _TEST_REPO_OWNER}, "name": _TEST_REPO_NAME},
            "sender": {"login": "octocat"},
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "accepted"
    assert called["event_type"] == "issue_comment"


def test_process_github_issue_uses_resolved_user_token_for_reaction(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def fake_get_or_resolve_thread_github_token(thread_id: str, email: str) -> str | None:
        captured["thread_id"] = thread_id
        captured["email"] = email
        return "user-token"

    async def fake_get_github_app_installation_token() -> str | None:
        return None

    async def fake_react_to_github_comment(
        repo_config: dict[str, str],
        comment_id: int,
        *,
        event_type: str,
        token: str,
        pull_number: int | None = None,
        node_id: str | None = None,
    ) -> bool:
        captured["reaction_token"] = token
        captured["comment_id"] = comment_id
        return True

    async def fake_fetch_issue_comments(
        repo_config: dict[str, str], issue_number: int, *, token: str | None = None
    ) -> list[dict[str, object]]:
        captured["fetch_token"] = token
        return []

    async def fake_is_thread_active(thread_id: str) -> bool:
        return False

    class _FakeRunsClient:
        async def create(self, *args, **kwargs) -> None:
            captured["run_created"] = True

    class _FakeLangGraphClient:
        runs = _FakeRunsClient()

    monkeypatch.setattr(
        webapp, "_get_or_resolve_thread_github_token", fake_get_or_resolve_thread_github_token
    )
    monkeypatch.setattr(
        webapp, "get_github_app_installation_token", fake_get_github_app_installation_token
    )
    monkeypatch.setattr(webapp, "_thread_exists", lambda thread_id: asyncio.sleep(0, result=False))
    monkeypatch.setattr(webapp, "react_to_github_comment", fake_react_to_github_comment)
    monkeypatch.setattr(webapp, "fetch_issue_comments", fake_fetch_issue_comments)
    monkeypatch.setattr(webapp, "is_thread_active", fake_is_thread_active)
    monkeypatch.setattr(webapp, "get_client", lambda url: _FakeLangGraphClient())
    monkeypatch.setattr(webapp, "GITHUB_USER_EMAIL_MAP", {"octocat": "octocat@example.com"})

    asyncio.run(
        webapp.process_github_issue(
            {
                "issue": {
                    "id": 12345,
                    "number": 42,
                    "title": "Fix the flaky test",
                    "body": "The test is failing intermittently.",
                    "html_url": f"https://github.com/{_TEST_REPO_FULL_NAME}/issues/42",
                },
                "comment": {"id": 999, "body": "@openswe please handle this"},
                "repository": {"owner": {"login": _TEST_REPO_OWNER}, "name": _TEST_REPO_NAME},
                "sender": {"login": "octocat"},
            },
            "issue_comment",
        )
    )

    assert captured["reaction_token"] == "user-token"
    assert captured["fetch_token"] == "user-token"
    assert captured["comment_id"] == 999
    assert captured["run_created"] is True


def test_process_github_issue_existing_thread_uses_followup_prompt(monkeypatch) -> None:
    captured: dict[str, object] = {}

    async def fake_get_or_resolve_thread_github_token(thread_id: str, email: str) -> str | None:
        return "user-token"

    async def fake_get_github_app_installation_token() -> str | None:
        return None

    async def fake_react_to_github_comment(
        repo_config: dict[str, str],
        comment_id: int,
        *,
        event_type: str,
        token: str,
        pull_number: int | None = None,
        node_id: str | None = None,
    ) -> bool:
        return True

    async def fake_fetch_issue_comments(
        repo_config: dict[str, str], issue_number: int, *, token: str | None = None
    ) -> list[dict[str, object]]:
        raise AssertionError("fetch_issue_comments should not be called for follow-up prompts")

    async def fake_thread_exists(thread_id: str) -> bool:
        return True

    async def fake_is_thread_active(thread_id: str) -> bool:
        return False

    class _FakeRunsClient:
        async def create(self, *args, **kwargs) -> None:
            captured["prompt"] = kwargs["input"]["messages"][0]["content"]

    class _FakeLangGraphClient:
        runs = _FakeRunsClient()

    monkeypatch.setattr(
        webapp, "_get_or_resolve_thread_github_token", fake_get_or_resolve_thread_github_token
    )
    monkeypatch.setattr(
        webapp, "get_github_app_installation_token", fake_get_github_app_installation_token
    )
    monkeypatch.setattr(webapp, "_thread_exists", fake_thread_exists)
    monkeypatch.setattr(webapp, "react_to_github_comment", fake_react_to_github_comment)
    monkeypatch.setattr(webapp, "fetch_issue_comments", fake_fetch_issue_comments)
    monkeypatch.setattr(webapp, "is_thread_active", fake_is_thread_active)
    monkeypatch.setattr(webapp, "get_client", lambda url: _FakeLangGraphClient())
    monkeypatch.setattr(webapp, "GITHUB_USER_EMAIL_MAP", {"octocat": "octocat@example.com"})
    monkeypatch.setattr(
        github_comments, "GITHUB_USER_EMAIL_MAP", {"octocat": "octocat@example.com"}
    )

    asyncio.run(
        webapp.process_github_issue(
            {
                "issue": {
                    "id": 12345,
                    "number": 42,
                    "title": "Fix the flaky test",
                    "body": "The test is failing intermittently.",
                    "html_url": f"https://github.com/{_TEST_REPO_FULL_NAME}/issues/42",
                },
                "comment": {
                    "id": 999,
                    "body": "@openswe please handle this",
                    "user": {"login": "octocat"},
                },
                "repository": {"owner": {"login": _TEST_REPO_OWNER}, "name": _TEST_REPO_NAME},
                "sender": {"login": "octocat"},
            },
            "issue_comment",
        )
    )

    assert "**octocat:**\n@openswe please handle this" in captured["prompt"]
    assert f"GH_TOKEN=dummy gh issue comment 42 --repo {_TEST_REPO_FULL_NAME}" in captured["prompt"]
    assert "--body-file github-issue-42-response.md" in captured["prompt"]
    assert "## Repository" not in captured["prompt"]

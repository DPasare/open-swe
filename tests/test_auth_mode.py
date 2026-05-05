from agent.utils import auth


def test_explicit_github_bot_auth_mode_enables_bot_token_only(monkeypatch) -> None:
    monkeypatch.setattr(auth, "GITHUB_AUTH_MODE", "bot")
    monkeypatch.setattr(auth, "LANGSMITH_API_KEY", "")
    monkeypatch.setattr(auth, "X_SERVICE_AUTH_JWT_SECRET", "")
    monkeypatch.setattr(auth, "USER_ID_API_KEY_MAP", "")

    assert auth.is_bot_token_only_mode() is True


def test_legacy_langsmith_env_still_enables_bot_token_only(monkeypatch) -> None:
    monkeypatch.setattr(auth, "GITHUB_AUTH_MODE", "")
    monkeypatch.setattr(auth, "LANGSMITH_API_KEY", "ls-key")
    monkeypatch.setattr(auth, "X_SERVICE_AUTH_JWT_SECRET", "")
    monkeypatch.setattr(auth, "USER_ID_API_KEY_MAP", "")

    assert auth.is_bot_token_only_mode() is True


def test_user_auth_config_disables_bot_token_only(monkeypatch) -> None:
    monkeypatch.setattr(auth, "GITHUB_AUTH_MODE", "")
    monkeypatch.setattr(auth, "LANGSMITH_API_KEY", "ls-key")
    monkeypatch.setattr(auth, "X_SERVICE_AUTH_JWT_SECRET", "jwt-secret")
    monkeypatch.setattr(auth, "USER_ID_API_KEY_MAP", "")

    assert auth.is_bot_token_only_mode() is False

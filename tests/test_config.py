"""Configuration tests: .env.example and the README Configuration table
stay in sync with ``app.config.Settings``, and ``from_env()`` parses
every variable. These guards exist so the next setting added to
``config.py`` fails loudly here until it is also documented."""

import os

import pytest

from app.config import Settings

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_EXAMPLE = os.path.join(PROJECT_ROOT, ".env.example")

# Env var -> (Settings field, example value, expected parsed value).
ENV_VARS = {
    "OPENAI_API_KEY": ("openai_api_key", "sk-test", "sk-test"),
    "OPENAI_BASE_URL": ("openai_base_url", "https://example.test/v1", "https://example.test/v1"),
    "CHAT_MODEL": ("chat_model", "gpt-test", "gpt-test"),
    "EMBEDDING_MODEL": ("embedding_model", "embed-test", "embed-test"),
    "QDRANT_URL": ("qdrant_url", "http://qdrant:6333", "http://qdrant:6333"),
    "QDRANT_PATH": ("qdrant_path", "/tmp/qdrant-test", "/tmp/qdrant-test"),
    "TOP_K": ("top_k", "7", 7),
    "CHUNK_SIZE": ("chunk_size", "800", 800),
    "CHUNK_OVERLAP": ("chunk_overlap", "50", 50),
    "HYBRID_RETRIEVAL": ("hybrid_retrieval", "true", True),
    "MULTI_QUERY_RETRIEVAL": ("multi_query_retrieval", "true", True),
    "CHAT_HISTORY_ENABLED": ("chat_history_enabled", "false", False),
    "CHAT_HISTORY_TURNS": ("chat_history_turns", "2", 2),
    "DEDUPE_ON_INGEST": ("dedupe_on_ingest", "true", True),
    "DEDUP_THRESHOLD": ("dedup_threshold", "0.95", 0.95),
}

# The defaults users see when a variable is unset (must match config.py
# and the README Configuration table).
DOCUMENTED_DEFAULTS = {
    "OPENAI_API_KEY": "",
    "OPENAI_BASE_URL": "https://api.openai.com/v1",
    "CHAT_MODEL": "gpt-4o-mini",
    "EMBEDDING_MODEL": "text-embedding-3-small",
    "QDRANT_URL": "",
    "QDRANT_PATH": "./data/qdrant",
    "TOP_K": 4,
    "CHUNK_SIZE": 600,
    "CHUNK_OVERLAP": 120,
    "HYBRID_RETRIEVAL": False,
    "MULTI_QUERY_RETRIEVAL": False,
    "CHAT_HISTORY_ENABLED": True,
    "CHAT_HISTORY_TURNS": 4,
    "DEDUPE_ON_INGEST": False,
    "DEDUP_THRESHOLD": 0.9,
}


def _env_example_keys():
    keys = []
    with open(ENV_EXAMPLE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            keys.append(line.split("=", 1)[0].strip())
    return keys


def _clear_env(monkeypatch):
    for key in ENV_VARS:
        monkeypatch.delenv(key, raising=False)


def test_env_example_lists_every_setting():
    """Every setting in config.py appears in .env.example (and no stale
    keys linger there)."""
    assert sorted(_env_example_keys()) == sorted(ENV_VARS)


def test_readme_documents_every_setting():
    """Every setting appears in the README Configuration table."""
    with open(os.path.join(PROJECT_ROOT, "README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    config_section = readme.split("## Configuration", 1)[1].split("## ", 1)[0]
    for key in ENV_VARS:
        assert f"`{key}`" in config_section, (
            f"{key} is missing from the README Configuration table"
        )


@pytest.mark.parametrize(
    "key,field,example,expected",
    [(k, v[0], v[1], v[2]) for k, v in ENV_VARS.items()],
    ids=list(ENV_VARS),
)
def test_from_env_reads_each_variable(monkeypatch, tmp_path, key, field, example, expected):
    monkeypatch.chdir(tmp_path)  # no stray .env file can leak values in
    _clear_env(monkeypatch)
    monkeypatch.setenv(key, example)
    assert getattr(Settings.from_env(), field) == expected


def test_defaults_when_env_empty(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _clear_env(monkeypatch)
    settings = Settings.from_env()
    for key, (field, _example, _expected) in ENV_VARS.items():
        assert getattr(settings, field) == DOCUMENTED_DEFAULTS[key], key


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1", True),
        ("true", True),
        ("True", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("", False),
    ],
)
def test_hybrid_retrieval_flag_parsing(monkeypatch, tmp_path, raw, expected):
    monkeypatch.chdir(tmp_path)
    _clear_env(monkeypatch)
    monkeypatch.setenv("HYBRID_RETRIEVAL", raw)
    assert Settings.from_env().hybrid_retrieval is expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1", True),
        ("true", True),
        ("True", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("", False),
    ],
)
def test_multi_query_retrieval_flag_parsing(monkeypatch, tmp_path, raw, expected):
    monkeypatch.chdir(tmp_path)
    _clear_env(monkeypatch)
    monkeypatch.setenv("MULTI_QUERY_RETRIEVAL", raw)
    assert Settings.from_env().multi_query_retrieval is expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1", True),
        ("true", True),
        ("True", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("", True),  # default-on: unset/empty means history stays on
    ],
)
def test_chat_history_enabled_flag_parsing(monkeypatch, tmp_path, raw, expected):
    monkeypatch.chdir(tmp_path)
    _clear_env(monkeypatch)
    monkeypatch.setenv("CHAT_HISTORY_ENABLED", raw)
    assert Settings.from_env().chat_history_enabled is expected


@pytest.mark.parametrize("key", ["TOP_K", "CHUNK_SIZE", "CHUNK_OVERLAP"])
def test_invalid_integer_raises(monkeypatch, tmp_path, key):
    monkeypatch.chdir(tmp_path)
    _clear_env(monkeypatch)
    monkeypatch.setenv(key, "not-a-number")
    with pytest.raises(ValueError):
        Settings.from_env()

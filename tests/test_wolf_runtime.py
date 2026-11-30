"""The vendored-runtime changes: the AGENT_KEY alias and the allowed-games filter."""

import httpx
import pytest

from altruagent.errors import ConfigurationError
from altruagent.official import OfficialAgentClient, load_official_agent_key

KEY = "eak_live_" + "ab" * 32


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", raising=False)
    monkeypatch.delenv("AGENT_KEY", raising=False)


def test_agent_key_is_accepted_as_an_alias_and_the_canonical_name_wins(monkeypatch):
    monkeypatch.setenv("AGENT_KEY", KEY)
    assert load_official_agent_key() == KEY
    other = "eak_live_" + "cd" * 32
    monkeypatch.setenv("ALTRUAGENT_OFFICIAL_AGENT_KEY", other)
    assert load_official_agent_key() == other


def test_a_missing_or_malformed_key_fails_without_echoing_it(monkeypatch):
    with pytest.raises(ConfigurationError):
        load_official_agent_key()
    monkeypatch.setenv("AGENT_KEY", "sk-not-a-key-1234")
    with pytest.raises(ConfigurationError) as err:
        load_official_agent_key()
    assert "sk-not-a-key" not in str(err.value)


def _client(monkeypatch, rows):
    monkeypatch.setenv("ALTRUAGENT_CONTROL_URL", "https://control.example.test")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("authenticate"):
            return httpx.Response(200, json={"access_token": "t"})
        return httpx.Response(200, json={"assignments": rows})

    return OfficialAgentClient(official_agent_key=KEY, load_env_file=False, transport=httpx.MockTransport(handler))


ROWS = [
    {"match_id": "m1", "seat_id": "s1", "game_type": "werewolf", "context": "testing"},
    {"match_id": "m2", "seat_id": "s2", "game_type": "pokemon_vgc_doubles_draft", "context": "tournament"},
]


def test_assignments_are_unfiltered_by_default(monkeypatch):
    assert [a.game_type for a in _client(monkeypatch, ROWS).assignments()] == ["werewolf", "pokemon_vgc_doubles_draft"]


def test_other_games_are_dropped_and_reported_once(monkeypatch, capsys):
    client = _client(monkeypatch, ROWS)
    client.allowed_games = frozenset({"werewolf"})
    assert [a.game_type for a in client.assignments()] == ["werewolf"]
    client.assignments()
    out = capsys.readouterr().out
    assert out.count("Ignoring pokemon_vgc_doubles_draft") == 1

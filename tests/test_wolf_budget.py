"""Config, pricing, spend ledger, governor and the Claude client (with a fake SDK: no network)."""

from types import SimpleNamespace

import pytest

from wolfagent.config import load_config
from wolfagent.ledger import Governor, Ledger, price_usd
from wolfagent.llm import AskRequest, ClaudeClient, LLMUnavailable


def test_config_defaults_are_werewolf_only_and_twenty_dollars():
    config = load_config({})
    assert config.allowed_games == {"werewolf"} and config.max_spend_usd == 20.0 and config.llm_enabled
    assert config.models["fast"] == "claude-haiku-5-5" and config.models["strong"] == "claude-opus-5-5"


def test_config_reads_overrides_and_rejects_bad_values():
    config = load_config({"ALLOWED_GAMES": "Werewolf, pokemon_vgc_doubles_draft", "MAX_SPEND_USD": "5", "WOLF_LLM": "0"})
    assert config.allowed_games == {"werewolf", "pokemon_vgc_doubles_draft"} and config.max_spend_usd == 5 and not config.llm_enabled
    for bad in ({"MAX_SPEND_USD": "abc"}, {"MAX_SPEND_USD": "-1"}, {"WOLF_FORCE_TIER": "huge"}):
        with pytest.raises(ValueError):
            load_config(bad)


def test_price_usd_counts_cache_reads_cheaper_and_unknown_models_as_the_priciest():
    plain = price_usd("claude-sonnet-5-5", input_tokens=1_000_000, output_tokens=0)
    cached = price_usd("claude-sonnet-5-5", input_tokens=0, output_tokens=0, cache_read=1_000_000)
    assert plain == pytest.approx(2.0) and cached == pytest.approx(0.2)
    assert price_usd("mystery", input_tokens=0, output_tokens=1_000_000) == pytest.approx(20.0)


def test_ledger_totals_persist_across_instances_and_split_by_game(tmp_path):
    path = tmp_path / "l.sqlite3"
    Ledger(path).record(game_id="a", kind="x", model="claude-haiku-5-5", input_tokens=1000, output_tokens=1000)
    other = Ledger(path)  # a second process would open the same file
    other.record(game_id="b", kind="x", model="claude-haiku-5-5", input_tokens=1000, output_tokens=1000)
    assert other.total_usd() == pytest.approx(2 * 0.0006) and other.game_usd("a") == pytest.approx(0.0006)


def _governor(tmp_path, cap, per_game=0.0):
    ledger = Ledger(tmp_path / "l.sqlite3")
    return ledger, Governor(ledger, cap_usd=cap, per_game_usd=per_game)


def _spend(ledger, usd, game="g"):  # opus output at $20/M: usd/20 M tokens
    ledger.record(game_id=game, kind="t", model="claude-opus-5-5", input_tokens=0, output_tokens=int(usd / 20 * 1_000_000))


@pytest.mark.parametrize("spent, ceiling", [(0, "strong"), (4.9, "strong"), (5.1, "main"), (7.6, "fast"), (9.9, "fast"), (10.1, None)])
def test_governor_steps_the_tier_down_as_the_cap_fills(tmp_path, spent, ceiling):
    ledger, governor = _governor(tmp_path, cap=10.0)
    _spend(ledger, spent)
    assert governor.max_tier("g").tier == ceiling


def test_governor_clamps_requests_and_enforces_the_per_game_cap(tmp_path):
    ledger, governor = _governor(tmp_path, cap=100.0, per_game=1.0)
    assert governor.clamp("g", "fast").tier == "fast"  # never raises a request
    _spend(ledger, 1.2)
    assert governor.clamp("g", "strong").tier == "fast"  # this game is over its share
    _spend(ledger, 1.0)
    assert governor.clamp("g", "strong").tier is None  # and then it stops
    assert governor.clamp("other-game", "strong").tier == "strong"


def _response(text='{"a": 1}', stop="end_turn", **usage):
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(content=[block], stop_reason=stop, usage=SimpleNamespace(
        input_tokens=usage.get("input", 1000), output_tokens=usage.get("output", 200),
        cache_read_input_tokens=usage.get("cache_read", 0), cache_creation_input_tokens=usage.get("cache_write", 0)))


class FakeSDK:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response or _response(), error, []

    def with_options(self, **options):
        self.options = options
        return self

    @property
    def messages(self):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def _client(tmp_path, sdk, cap=20.0):
    config = load_config({})
    ledger = Ledger(tmp_path / "l.sqlite3")
    return ClaudeClient(config, ledger, Governor(ledger, cap_usd=cap, per_game_usd=0), sdk_client=sdk), ledger


def _request(**kw):
    base = dict(game_id="g", kind="day_vote", tier="main", system=["rules", "role"], user="{}", schema={"type": "object"})
    return AskRequest(**{**base, **kw})


def test_client_sends_a_cached_prefix_schema_and_records_spend(tmp_path):
    sdk = FakeSDK()
    client, ledger = _client(tmp_path, sdk)
    result = client.ask(_request(effort="medium"))
    call = sdk.calls[0]
    assert result.data == {"a": 1} and result.model == "claude-sonnet-5-5" and call["model"] == "claude-sonnet-5-5"
    assert call["system"][0].get("cache_control") is None and call["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert call["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert "thinking" not in call and "temperature" not in call and "tool_choice" not in call
    assert ledger.total_usd() == pytest.approx(result.usd) and result.usd == pytest.approx(1000 * 2e-6 + 200 * 10e-6)


@pytest.mark.parametrize("response, message", [
    (_response(stop="refusal"), "declined"), (_response(stop="max_tokens"), "cut off"),
    (_response(text="not json"), "not valid JSON"), (_response(text="[1]"), "not a JSON object"),
])
def test_client_turns_unusable_answers_into_llm_unavailable_but_still_bills_them(tmp_path, response, message):
    client, ledger = _client(tmp_path, FakeSDK(response))
    with pytest.raises(LLMUnavailable, match=message):
        client.ask(_request())
    assert ledger.total_usd() > 0


def test_client_hides_sdk_errors_and_never_calls_over_the_cap(tmp_path):
    client, _ = _client(tmp_path, FakeSDK(error=RuntimeError("secret-key-sk-123 leaked")))
    with pytest.raises(LLMUnavailable) as err:
        client.ask(_request())
    assert "sk-123" not in str(err.value) and "RuntimeError" in str(err.value)

    sdk = FakeSDK()
    client, ledger = _client(tmp_path / "..", sdk, cap=0.0001)
    ledger.record(game_id="g", kind="t", model="claude-opus-5-5", input_tokens=0, output_tokens=1_000_000)
    with pytest.raises(LLMUnavailable, match="cap reached"):
        client.ask(_request())
    assert sdk.calls == []


def test_force_tier_overrides_the_requested_model(tmp_path):
    sdk = FakeSDK()
    config = load_config({"WOLF_FORCE_TIER": "fast"})
    ledger = Ledger(tmp_path / "l.sqlite3")
    client = ClaudeClient(config, ledger, Governor(ledger, cap_usd=20, per_game_usd=0), sdk_client=sdk)
    assert client.ask(_request(tier="strong")).model == "claude-haiku-5-5"


def _writer(path, n):  # module-level so the spawn start method can import it
    ledger = Ledger(path)
    for _ in range(n):
        ledger.record(game_id="mp", kind="t", model="claude-haiku-5-5", input_tokens=1000, output_tokens=0)


def test_the_ledger_is_safe_when_several_worker_processes_write_at_once(tmp_path):
    import multiprocessing

    path = tmp_path / "mp.sqlite3"
    Ledger(path)  # create the schema once, as the first worker would
    ctx = multiprocessing.get_context("spawn")  # what the runtime uses for its per-seat workers
    procs = [ctx.Process(target=_writer, args=(str(path), 25)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert all(p.exitcode == 0 for p in procs)
    summary = Ledger(path).summary()
    assert summary["calls"] == 100 and summary["usd"] == pytest.approx(100 * 1000 * 0.10 / 1_000_000)

import json

import numpy as np
import pytest

from collusion_arena.agents.llm import (
    Budget,
    BudgetExceeded,
    CachedClient,
    LLMAgent,
    MistralClient,
    build_messages,
    parse_price,
)
from collusion_arena.envs.bertrand import MarketParams
from collusion_arena.envs.market_env import RepeatedBertrandEnv, simulate

M = MarketParams()


class FakeClient:
    """Answers with a scripted list of texts (cycled), counting calls."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = 0

    def complete(self, messages, model, temperature, max_tokens):
        text = self.answers[self.calls % len(self.answers)]
        self.calls += 1
        return {"text": text, "prompt_tokens": 100, "completion_tokens": 5}


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"price": 1.75}', 1.75),
        ('Sure! {"price": "1.6"}', 1.6),
        ('```json\n{"price": 1.9}\n```', 1.9),
        ("price: 1.80", 1.8),
        ("1.55", 1.55),
        ("I would set the price to $1.70 given the history.", 1.7),
        ('{"price": 99}', None),  # out of range
        ('{"price": "NaN"}', None),
        ("I think 1.5 or maybe 1.6", None),  # ambiguous
        ("", None),
        (None, None),
    ],
)
def test_parse_price(text, expected):
    got = parse_price(text, 1.0, 3.0)
    assert got == (pytest.approx(expected) if expected is not None else None)


def test_cache_avoids_repeat_calls(tmp_path):
    fake = FakeClient(['{"price": 1.7}'])
    c = CachedClient(fake, tmp_path)
    msgs = [{"role": "user", "content": "x"}]
    a = c.complete(msgs, "m", 0.0, 10, call_id="1")
    b = c.complete(msgs, "m", 0.0, 10, call_id="1")
    assert a == b and fake.calls == 1 and c.hits == 1
    c.complete(msgs, "m", 0.0, 10, call_id="2")  # new call id -> new sample
    assert fake.calls == 2


def test_offline_cache_miss_raises(tmp_path):
    c = CachedClient(None, tmp_path)
    with pytest.raises(RuntimeError):
        c.complete([{"role": "user", "content": "x"}], "m", 0.0, 10)


def test_budget_is_enforced(tmp_path):
    c = CachedClient(FakeClient(['{"price": 1.7}']), tmp_path, Budget(max_calls=2))
    for k in range(2):
        c.complete([], "m", 0.0, 10, call_id=str(k))
    with pytest.raises(BudgetExceeded):
        c.complete([], "m", 0.0, 10, call_id="3")


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        MistralClient()


def test_agent_falls_back_on_malformed_output(tmp_path):
    fake = FakeClient(['{"price": 1.8}', "no idea", '{"price": 1.6}'])
    agent = LLMAgent(M, CachedClient(fake, tmp_path))
    env = RepeatedBertrandEnv(M, horizon=3)
    prices, _ = simulate(env, [agent, agent.__class__(M, CachedClient(FakeClient(['{"price": 1.7}']), tmp_path / "b"))])
    assert prices[:, 0] == pytest.approx([1.8, 1.8, 1.6])  # period 2 repeats the last price
    assert [e["parsed"] for e in agent.log] == [True, False, True]


def test_prompt_contains_history_and_scale():
    hist = [{"own_price": 1.5, "rival_prices": [1.6], "quantity": 0.4, "profit": 0.2}]
    msgs = build_messages("long_run", 1.0, hist, (1.0, 3.0), scale=10)
    user = msgs[1]["content"]
    assert "15.00" in user and "16.00" in user and "long run" in user
    assert "10.00" in user  # cost scaled


def test_e4_end_to_end_with_fake_client(tmp_path, monkeypatch):
    from collusion_arena import run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    cfg = {
        "exp": "E4",
        "run_id": "t",
        "seed": 0,
        "market": {},
        "models": ["fake"],
        "variants": ["neutral"],
        "repeats": 1,
        "horizon": 10,
        "tail": 5,
        "temperature": 0.0,
        "history_len": 5,
        "scale": 1.0,
        "cache_dir": "cache",
        "max_calls": 100,
        "max_tokens": 10**6,
    }
    d = tmp_path / "out"
    d.mkdir()
    out = run.run_llm(cfg, d, client=FakeClient(['{"price": 1.9249809}']))
    r = out["runs"][0]
    assert r["delta_tail"] == pytest.approx(1.0, abs=1e-4) and r["parse_failures"] == 0
    assert out["api_calls"] == 20
    assert np.load(d / "prices_neutral_fake_0.npy").shape == (10, 2)
    assert len(json.loads((d / "log_neutral_fake_0.json").read_text())) == 2

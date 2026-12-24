"""Tests for F-token-gate (ROUGE_FIX_TOKEN_GATE, default OFF)."""
from __future__ import annotations

from classifier import classify, estimate_tokens
import classifier.entropy as entropy_mod


def _make_words(n_words: int, token_word: str) -> str:
    return " ".join([token_word] * n_words)


def test_token_gate_off_uses_len_div_4(monkeypatch) -> None:
    monkeypatch.delenv("ROUGE_FIX_TOKEN_GATE", raising=False)
    entropy_mod._TOKEN_COUNT_CACHE.clear()

    def _boom(*args, **kwargs):
        raise AssertionError("/token-count must not be called when ROUGE_FIX_TOKEN_GATE is OFF")

    monkeypatch.setattr(entropy_mod.requests, "post", _boom)

    # len//4 >= 4000 (e.g. ~4737), even though real tokens = 2707
    long_word_text = ("Summarize this note: " + ("internationalization " * 900)).strip()
    assert len(long_word_text) // 4 >= 4000
    assert estimate_tokens(long_word_text) == len(long_word_text) // 4
    res_a = classify(long_word_text)
    assert res_a.clauses[0].base_entropy == "high"

    # len//4 < 4000 (e.g. ~2500), even though real tokens = 4300
    short_tok_text = ("Summarize this note: " + ("a 1 b 2 " * 1240)).strip()
    assert 2000 <= len(short_tok_text) // 4 < 4000
    assert estimate_tokens(short_tok_text) == len(short_tok_text) // 4
    res_b = classify(short_tok_text)
    assert res_b.clauses[0].base_entropy == "low"


def test_token_gate_on_uses_real_count_caches_and_falls_back(monkeypatch) -> None:
    monkeypatch.setenv("ROUGE_FIX_TOKEN_GATE", "1")
    entropy_mod._TOKEN_COUNT_CACHE.clear()

    calls = 0

    def _fake_post(url, json=None, timeout=5):
        nonlocal calls
        calls += 1
        prompt = (json or {}).get("prompt", "")
        real = 2707 if "internationalization" in prompt else 4300

        class _Resp:
            def raise_for_status(self): pass
            def json(self): return {"input_tokens": real}

        return _Resp()

    monkeypatch.setattr(entropy_mod.requests, "post", _fake_post)

    # 2,707 real tokens (len//4 ~4737 in [2000, 8000]): must NOT escalate when ON
    text_2707 = ("Summarize this note: " + ("internationalization " * 900)).strip()
    assert 4000 <= len(text_2707) // 4 <= 8000
    assert estimate_tokens(text_2707) == 2707
    assert estimate_tokens(text_2707) == 2707  # cached per prompt hash
    assert calls == 1
    assert classify(text_2707).clauses[0].base_entropy == "low"

    # 4,300 real tokens (len//4 ~2485 in [2000, 8000]): MUST escalate when ON
    text_4300 = ("Summarize this note: " + ("a 1 b 2 " * 1240)).strip()
    assert 2000 <= len(text_4300) // 4 < 4000
    assert estimate_tokens(text_4300) == 4300
    assert classify(text_4300).clauses[0].base_entropy == "high"
    assert calls == 2

    # Outside [2000, 8000]: uses len//4 with zero HTTP calls
    small = "Summarize this short note."
    assert estimate_tokens(small) == max(1, len(small) // 4)
    assert calls == 2

    # Fallback on /token-count error
    entropy_mod._TOKEN_COUNT_CACHE.clear()
    monkeypatch.setattr(
        entropy_mod.requests,
        "post",
        lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("down")),
    )
    assert estimate_tokens(text_2707) == len(text_2707) // 4

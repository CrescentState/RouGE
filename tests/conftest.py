"""Shared test defaults.

The parse break-even check is a production routing rule. Most unit tests mock
`decompose` with a tiny synthetic prompt ("test prompt"), which would always
fall below the break-even threshold, so the rule is disabled by default here.
Tests that cover the break-even set ROUGE_BREAKEVEN=1 explicitly.
"""

import pytest


@pytest.fixture(autouse=True)
def _default_feature_switches(monkeypatch):
    monkeypatch.setenv("ROUGE_BREAKEVEN", "0")


@pytest.fixture(scope="session")
def llama_cpp_module():
    """llama_cpp, or skip when its DLL cannot load (CUDA/DLL policy)."""
    try:
        import llama_cpp
    except Exception as exc:  # ImportError, OSError from a blocked DLL, ...
        pytest.skip(f"llama_cpp unavailable: {exc}")
    return llama_cpp

import json
import sys, pathlib
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from classifier import classify
from classifier import aggregate as aggregate_module
from classifier.segment import segment

def test_simple():
    r = classify("Summarize this article in five bullet points.")
    assert r.aggregate_label == "simple"
    assert r.clauses[0].task_type == "summarization"

def test_mixed_intent():
    r = classify("Summarize this server log and also write a python script to fix the errors.")
    assert r.aggregate_label == "mixed_intent"
    assert len(r.clauses) == 2

def test_no_false_split_in_quotes():
    r = classify('Write code that prints "and then again" to the console.')
    assert len(r.clauses) == 1

def test_unknown_is_conservative():
    r = classify("Debate whether numbers exist independently of observers.")
    assert r.clauses[0].task_type == "unknown"

def test_creative_writing_is_simple():
    r = classify("Tell me a story about a dragon knight in medieval France.")
    assert r.aggregate_label == "simple"
    assert r.clauses[0].task_type == "creative_writing"

def test_story_then_extract_is_mixed_intent():
    r = classify("Give me a story on discipline and extract the key points")
    assert [clause.task_type for clause in r.clauses] == [
        "creative_writing",
        "extraction",
    ]
    assert r.aggregate_label == "mixed_intent"

def test_contract_serializable():
    r = classify("Extract all dates from this text. Then summarize it.")
    json.loads(r.model_dump_json())

def test_plain_and_before_task_verb_splits():
    assert segment("Write a story and extract its lessons") == [
        "Write a story",
        "extract its lessons",
    ]

def test_plain_and_in_noun_phrase_does_not_split():
    assert segment("Explain the relationship between research and development.") == [
        "Explain the relationship between research and development."
    ]

def test_plain_and_inside_quotes_does_not_split():
    assert segment('Explain the phrase "write and extract the result" briefly.') == [
        'Explain the phrase "write and extract the result" briefly.'
    ]

def test_and_before_point_splits_story_and_key_points():
    assert segment(
        "Generate a short story about a family and point out the key points of the story"
    ) == [
        "Generate a short story about a family",
        "point out the key points of the story",
    ]

def test_story_plus_key_points_is_mixed_intent():
    r = classify(
        "Generate a short story about a family and point out the key points of the story"
    )
    assert [clause.task_type for clause in r.clauses] == [
        "creative_writing",
        "extraction",
    ]
    assert r.aggregate_label == "mixed_intent"

def test_instruction_head_beats_pasted_attachment():
    r = classify(
        "Extract all dates from this text: kickoff 2026-03-01, review March 15 2026."
    )
    assert r.clauses[0].task_type == "extraction"
    assert r.aggregate_label == "simple"

def test_summarize_head_with_article_body():
    r = classify(
        "Summarize this article in five bullet points: The council met Tuesday."
    )
    assert r.clauses[0].task_type == "summarization"

def test_url_colon_does_not_split_instruction():
    assert segment("visit http://example.com for details") == [
        "visit http://example.com for details"
    ]

def test_leading_connector_stripped_after_sentence_split():
    assert segment("Extract the table totals; moreover, write a SQL query") == [
        "Extract the table totals;",
        "write a SQL query",
    ]


def test_comma_before_task_verb_splits_deliverables():
    assert segment(
        "Extract all email addresses from the logs, write a script that "
        "validates them, and summarize what you found."
    ) == [
        "Extract all email addresses from the logs",
        "write a script that validates them",
        "summarize what you found.",
    ]


def test_comma_inside_list_or_subordinate_clause_does_not_split():
    assert segment("Write a function that parses, validates, and stores records.") == [
        "Write a function that parses, validates, and stores records."
    ]
    assert segment("Create a tool that can sort, filter, and map the records.") == [
        "Create a tool that can sort, filter, and map the records."
    ]

def test_mixed_table_totals_and_sql_query():
    r = classify("Extract the table totals; moreover, write a SQL query that reproduces them.")
    assert [clause.task_type for clause in r.clauses] == [
        "extraction",
        "code_generation",
    ]
    assert r.aggregate_label == "mixed_intent"


@pytest.fixture
def fix_segmentation_off(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "0")


@pytest.mark.usefixtures("fix_segmentation_off")
def test_classify_embeds_clauses_in_one_batch(monkeypatch):
    calls = []
    fake_bank = {
        "summarization": [("sum", [1.0, 0.0])],
        "extraction": [("ext", [0.0, 1.0])],
    }
    monkeypatch.setattr(aggregate_module, "_load_bank", lambda: fake_bank)
    monkeypatch.setattr(aggregate_module, "get_backend", lambda: "minilm")

    def fake_embed_many(texts):
        calls.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(aggregate_module, "embed_many", fake_embed_many)

    result = aggregate_module.classify("First clause here. Second clause here.")

    assert len(calls) == 1
    assert len(calls[0]) == 2
    assert [clause.task_type for clause in result.clauses] == [
        "summarization",
        "summarization",
    ]


def test_bank_vectors_cached_and_reused(monkeypatch, tmp_path):
    bank_file = tmp_path / "prototype_bank.json"
    bank_file.write_text(
        json.dumps(
            {
                "summarization": ["summarize this text", "give a short summary"],
                "extraction": ["extract the dates", "list the names"],
            }
        )
    )
    monkeypatch.setattr(aggregate_module, "_BANK_PATH", bank_file)
    monkeypatch.setattr(
        aggregate_module, "_VECTORS_PATH", tmp_path / "prototype_vectors.json"
    )
    monkeypatch.setattr(aggregate_module, "_BANK", None)
    calls = []
    monkeypatch.setattr(
        aggregate_module,
        "embed_many",
        lambda texts: (calls.append(list(texts)), [[float(len(t)), 0.0] for t in texts])[1],
    )
    monkeypatch.setattr(
        aggregate_module, "embed", lambda text: [float(len(text)), 0.0]
    )

    first = aggregate_module._load_bank()
    assert calls  # cache miss encodes
    encoded_calls = len(calls)

    monkeypatch.setattr(aggregate_module, "_BANK", None)
    second = aggregate_module._load_bank()
    assert len(calls) == encoded_calls  # cache hit: no new encodes
    for ttype in first:
        assert [vec for _, vec in second[ttype]] == [vec for _, vec in first[ttype]]

    bank_file.write_text(
        json.dumps(
            {
                "summarization": ["summarize this text", "give a short summary"],
                "extraction": ["extract the dates", "list the names", "find the ids"],
            }
        )
    )
    monkeypatch.setattr(aggregate_module, "_BANK", None)
    aggregate_module._load_bank()
    assert len(calls) > encoded_calls  # stale cache recomputes


def test_classify_embeds_clauses_in_one_batch_flags_on(monkeypatch):
    monkeypatch.setenv("ROUGE_FIX_SEGMENTATION", "1")
    calls = []
    fake_bank = {
        "summarization": [("sum", [1.0, 0.0])],
        "extraction": [("ext", [0.0, 1.0])],
    }
    monkeypatch.setattr(aggregate_module, "_load_bank", lambda: fake_bank)
    monkeypatch.setattr(aggregate_module, "get_backend", lambda: "minilm")

    def fake_embed_many(texts):
        calls.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(aggregate_module, "embed_many", fake_embed_many)

    # Sentences lacking task verbs stay merged in one clause under SEG-2
    merged = aggregate_module.classify("First clause here. Second clause here.")
    assert len(calls) == 1
    assert len(calls[0]) == 1
    assert len(merged.clauses) == 1

    # Sentences with task verbs still split and embed in one batch of 2
    calls.clear()
    split_res = aggregate_module.classify(
        "Summarize the incident log. Extract the error codes."
    )
    assert len(calls) == 1
    assert len(calls[0]) == 2
    assert len(split_res.clauses) == 2


def test_minilm_fallback_logs_warning_and_sets_flag(monkeypatch, caplog):
    import logging
    import types
    from classifier import embedder

    orig = (
        embedder._MODEL,
        embedder._MODEL_ATTEMPTED,
        embedder._WARMUP_COMPLETE,
        embedder.FALLBACK_ACTIVE,
        embedder.FALLBACK_REASON,
        embedder._FALLBACK_WARNED,
    )
    try:
        embedder._MODEL = None
        embedder._MODEL_ATTEMPTED = False
        embedder._WARMUP_COMPLETE = False
        embedder.FALLBACK_ACTIVE = False
        embedder.FALLBACK_REASON = None
        embedder._FALLBACK_WARNED = False

        class _BoomST:
            def __init__(self, *args, **kwargs):
                raise OSError("offline cache missing")

        fake_mod = types.SimpleNamespace(SentenceTransformer=_BoomST)
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

        with caplog.at_level(logging.WARNING, logger=embedder.__name__):
            assert embedder.get_backend() == "hash-fallback"
            assert embedder.get_backend() == "hash-fallback"

        assert embedder.FALLBACK_ACTIVE is True
        assert "offline cache missing" in (embedder.FALLBACK_REASON or "")
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "offline cache missing" in warnings[0].getMessage()
    finally:
        (
            embedder._MODEL,
            embedder._MODEL_ATTEMPTED,
            embedder._WARMUP_COMPLETE,
            embedder.FALLBACK_ACTIVE,
            embedder.FALLBACK_REASON,
            embedder._FALLBACK_WARNED,
        ) = orig

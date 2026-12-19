# RouGE / MemGate Public Interface Contracts

> **Status: FROZEN — add optional fields only.**
> Do not rename, remove, or change the types of existing fields, endpoints, or CSV columns.

---

## 1. Segmenter Output (`classifier/segment.py`) — *frozen: add optional fields only*

- `segment(prompt: str) -> list[str]`
  Returns an ordered list of instruction clause strings (payload stripped).
- `segment_with_payload(prompt: str) -> tuple[list[str], str]`
  Returns `(clauses, payload)` where `payload` is attached source material (log block, code fence, or labelled block) and is never included in `clauses`.
- `split_payload(prompt: str) -> tuple[str, str]`
  Returns `(instructions, payload)`.

---

## 2. `ClassificationResult` & `Clause` (`classifier/contracts.py`) — *frozen: add optional fields only*

- `TaskType`: `Literal["summarization", "extraction", "code_generation", "creative_writing", "unknown"]`
- `Entropy`: `Literal["low", "high"]`
- `Label`: `Literal["simple", "complex", "mixed_intent"]`

### `Clause`
| Field | Type | Constraints / Default |
|---|---|---|
| `id` | `int` | 1-based index |
| `text` | `str` | instruction clause text |
| `task_type` | `TaskType` | — |
| `confidence` | `float` | `0.0 <= confidence <= 1.0` |
| `margin` | `float` | `0.0 <= margin <= 2.0` |
| `token_count` | `int` | instruction tokens only |
| `base_entropy` | `Entropy` | `"low" \| "high"` |
| `payload` | `str` | `""` |
| `payload_token_count` | `int` | `0` |

### `ClassificationResult`
| Field | Type | Constraints / Default |
|---|---|---|
| `prompt_id` | `str` | — |
| `clauses` | `list[Clause]` | — |
| `aggregate_label` | `Label` | `"simple" \| "complex" \| "mixed_intent"` |
| `segmentation_method` | `Literal["sentence_split_conjunction"]` | — |
| `notes` | `Optional[str]` | `None` |
| `payload` | `str` | `""` |
| `payload_token_count` | `int` | `0` |

---

## 3. Entropy Label Values (`classifier/entropy.py`) — *frozen: add optional fields only*

- Per-clause entropy: `"low"` or `"high"` (`Entropy`).
- Prompt-level aggregate label: `"simple"`, `"complex"`, or `"mixed_intent"` (`Label`).
- `TYPE_PRIOR`: `summarization -> "low"`, `extraction -> "low"`, `creative_writing -> "low"`, `code_generation -> "high"`, `unknown -> "high"`.
- `LENGTH_ESCALATION_TOKENS = 4000` (escalates `"low"` -> `"high"` when `token_count >= 4000`).

---

## 4. `DagPayload` & DAG Models (`DAG/dag_models.py`) — *frozen: add optional fields only*

### `DagNode`
| Field | Type | Constraints / Default |
|---|---|---|
| `node_id` | `str` | `min_length=1` |
| `text` | `str` | `min_length=1` |
| `intent_type` | `str` | `"simple" \| "complex" \| "mixed_intent"` |
| `token_length` | `int` | `>= 0` |
| `atomic` | `bool` | `False` |
| `payload` | `str` | `""` |
| `payload_token_count` | `int` | `0` |

### `DagEdge`
| Field | Type | Constraints / Default |
|---|---|---|
| `from_` (alias `"from"`) | `str` | `min_length=1` |
| `to` | `str` | `min_length=1` |

### `DagPayload`
| Field | Type | Constraints / Default |
|---|---|---|
| `nodes` | `List[DagNode]` | `min_length=1, max_length=4` |
| `edges` | `List[DagEdge]` | `default_factory=list, max_length=12` |

### `Int4Response`
- `status: int`, `model: str`, `clause_id: str`, `latency_ms: Optional[int] = None`, `dag: DagPayload`

### `ValidatedDag`
- `clause_id: str`, `nodes: List[DagNode]`, `edges: List[DagEdge] = []`, `execution_order: List[str] = []`, `is_valid: bool = True`, `validation_error: Optional[str] = None`

---

## 5. FastAPI Endpoints (`Setup/api.py`) — *frozen: add optional fields only*

### `POST /generate`
- **Request (`PromptRequest`):**
  `request_id: str`, `baseline_mode: str`, `prompt: str`, `engine: str` (`"INT4" | "INT8"`), `system_prompt: str`, `max_tokens: int`, `grammar: str | None = None`, `temperature: float | None = None`, `seed: int | None = None`, `min_tokens: int = 0`, `reset_cache: bool = False`.
- **Response (JSON object):**
  `response: str`, `latency_seconds: float`, `input_tokens: int`, `generated_tokens: int`, `max_tokens_used: int`, `context_size: int`, `timings: dict`.

### `POST /token-count`
- **Request (`TokenCountRequest`):**
  `prompt: str`, `engine: str`, `system_prompt: str`, `reserved_output_tokens: int`, `safety_margin_tokens: int`.
- **Response (JSON object):**
  `input_tokens: int`, `context_size: int`, `safety_margin_tokens: int`, `available_output_tokens: int`, `reserved_output_tokens: int`, `fits: bool`.

### `GET /telemetry`
- **Response (JSON object):**
  `free_vram_mb: int`, `total_vram_mb: int`, `wattage_w: float`, `temperature_c: int`.

---

## 6. `benchmark_runs.csv` Columns (`benchmark.py`: `RUN_FIELDS`) — *frozen: add optional fields only*

Exact ordered header (22 columns):
`run_id,timestamp,prompt_hash,mode,success,duration_seconds,sample_count,energy_joules,average_power_w,peak_power_w,average_used_vram_mb,peak_used_vram_mb,minimum_free_vram_mb,peak_temperature_c,average_gpu_util_pct,peak_gpu_util_pct,input_tokens,output_tokens,task_count,synthesis_rounds,warning_count,error`

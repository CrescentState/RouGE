import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
import pynvml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
from llama_cpp import (
    Llama,
    LlamaGrammar,
    LogitsProcessorList,
    llama_perf_context,
    llama_perf_context_reset,
    llama_vocab_is_eog,
)

from generation import (
    BATCH_SIZE,
    CONTEXT_SIZE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_SAFETY_MARGIN_TOKENS,
    MAX_REQUESTED_TOKENS,
    QWEN_STOP_SEQUENCES,
    ContextWindowExceeded,
    calculate_token_budget,
    count_formatted_tokens,
    format_qwen_prompt,
)
from startup import (
    REQUEST_FIELDS,
    TELEMETRY_FIELDS,
    ApiAlreadyRunningError,
    ApiInstanceLock,
    append_capped_row,
    gpu_allocation_message,
    should_log_request,
)

# Acquire this before CUDA/model initialization. Uvicorn imports the application
# before binding its port, so a port conflict alone cannot prevent a second
# process from loading duplicate models into VRAM.
try:
    _INSTANCE_LOCK = ApiInstanceLock().acquire()
except ApiAlreadyRunningError as exc:
    # Exit with one actionable line instead of a startup traceback; the other
    # server is already serving, so this process has nothing left to do.
    raise SystemExit(f"[RouGE] {exc}") from None

# 1. Initialize Hardware Hooks
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

# 2. File Setup for Telemetry and Evaluation
SETUP_DIR = Path(__file__).resolve().parent
MODEL_DIR = SETUP_DIR / "models"
TELEMETRY_LOG = SETUP_DIR / "telemetry_log.csv"
REQUEST_LOG = SETUP_DIR / "request_metrics.csv"

# 3. Continuous Background Telemetry Logger
async def log_telemetry():
    while True:
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu

        used_mb = info.used // (1024 ** 2)
        free_mb = info.free // (1024 ** 2)

        append_capped_row(
            TELEMETRY_LOG,
            TELEMETRY_FIELDS,
            {
                "timestamp": round(time.time(), 2),
                "used_vram_mb": used_mb,
                "free_vram_mb": free_mb,
                "power_w": power,
                "temp_c": temp,
                "gpu_util_pct": util,
            },
        )
        
        await asyncio.sleep(1.0) 

# 4. FastAPI Lifespan Context
@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(log_telemetry())
    yield
    task.cancel()

app = FastAPI(title="RouGE Contract 3 API", lifespan=lifespan)

# 5. Load Heterogeneous Engines
def load_engine(engine_name: str, model_path: str):
    print(
        f"Loading {engine_name} Engine "
        f"(context={CONTEXT_SIZE}, batch={BATCH_SIZE})..."
    )
    try:
        return Llama(
            model_path=model_path,
            n_gpu_layers=-1,
            n_ctx=CONTEXT_SIZE,
            n_batch=BATCH_SIZE,
        )
    except (RuntimeError, ValueError) as exc:
        try:
            free_vram_mb = int(pynvml.nvmlDeviceGetMemoryInfo(handle).free // (1024**2))
        except Exception:
            free_vram_mb = None
        raise RuntimeError(
            gpu_allocation_message(
                engine_name,
                free_vram_mb=free_vram_mb,
                context_size=CONTEXT_SIZE,
                batch_size=BATCH_SIZE,
            )
        ) from exc


int4_engine = load_engine(
    "INT4", str(MODEL_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf")
)
int8_engine = load_engine(
    "INT8", str(MODEL_DIR / "qwen2.5-1.5b-instruct-q8_0.gguf")
)

# 5b. Parallel execution slots (request handling + concurrency only).
# llama-cpp-python exposes no parallel slots on one shared context, so
# same-engine overlap comes from a small pool of model instances instead.
# ROUGE_PARALLEL_SLOTS (default 1 = today's behavior: one instance + lock).
# Pools expand lazily inside request handling and only with enough free VRAM
# for another resident instance (weights + context); otherwise requests queue
# on the existing slots, exactly like the single-slot setup. Nothing in the
# model-loading section above is changed; the pool reuses its factory.
def _parallel_slots() -> int:
    try:
        return max(1, int(os.getenv("ROUGE_PARALLEL_SLOTS", "1") or 1))
    except ValueError:
        return 1


PARALLEL_SLOTS = _parallel_slots()
_ENGINE_MODEL_FILES = {
    "INT4": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "INT8": "qwen2.5-1.5b-instruct-q8_0.gguf",
}
# Free VRAM required before opening an extra resident slot.
_SLOT_VRAM_FLOOR_MB = {"INT4": 1536, "INT8": 3072}
_ENGINE_POOLS: dict[str, list] = {
    "INT4": [(int4_engine, threading.Lock())],
    "INT8": [(int8_engine, threading.Lock())],
}
_POOL_GUARD = threading.Lock()


def _vram_allows_new_slot(engine: str) -> bool:
    try:
        free_mb = pynvml.nvmlDeviceGetMemoryInfo(handle).free // (1024**2)
    except Exception:
        return False
    return free_mb >= _SLOT_VRAM_FLOOR_MB[engine]


def _acquire_engine_slot(engine: str):
    """Return a held (model, lock) pair for one request.

    Reuses a free slot when available; opens a new resident instance up to
    PARALLEL_SLOTS when VRAM allows; otherwise blocks on the first slot
    (same behavior as the old single lock). Callers must release the lock.
    """
    pool = _ENGINE_POOLS[engine]
    for model, lock in list(pool):
        if lock.acquire(blocking=False):
            return model, lock
    with _POOL_GUARD:
        if len(pool) < PARALLEL_SLOTS and _vram_allows_new_slot(engine):
            try:
                model = load_engine(
                    f"{engine}-slot{len(pool)}",
                    str(MODEL_DIR / _ENGINE_MODEL_FILES[engine]),
                )
            except Exception as exc:
                print(f"[WARN] slot expansion failed ({exc}); queuing instead")
            else:
                lock = threading.Lock()
                lock.acquire()
                pool.append((model, lock))
                print(f"[INFO] opened {engine} slot {len(pool)}/{PARALLEL_SLOTS}")
                return model, lock
        first_model, first_lock = pool[0]
    first_lock.acquire()
    return first_model, first_lock

# 6. Dynamic Evaluation Payload
class PromptRequest(BaseModel):
    request_id: str
    baseline_mode: str
    prompt: str
    engine: str
    system_prompt: str = "You are a helpful AI assistant. Answer concisely."
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=MAX_REQUESTED_TOKENS)
    # Optional GBNF grammar: constrains decoding (e.g. compact DAG JSON) so
    # the planner cannot emit prose or malformed structure.
    grammar: str | None = None
    # Determinism for benchmark protocol runs (temperature 0 + fixed seed).
    # None keeps llama.cpp's defaults for normal interactive use.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = None
    # Mask EOS until this many tokens were generated, so two engines compared
    # at the same max_tokens really produce the same output length instead of
    # one stopping early and skewing energy per token.
    min_tokens: int = Field(default=0, ge=0, le=MAX_REQUESTED_TOKENS)
    # Drop the KV prefix cache before this call so prefill scaling is measured
    # on a cold context instead of a cached system directive.
    reset_cache: bool = False


@lru_cache(maxsize=8)
def _compiled_grammar(text: str) -> LlamaGrammar:
    return LlamaGrammar.from_string(text, verbose=False)


def _eog_token_ids(model: Llama) -> list[int]:
    """Every end-of-generation token id for this vocabulary.

    llama-cpp-python breaks the completion loop on `llama_vocab_is_eog`, not
    just on the EOS id, so a fixed-length run must mask the whole EOG set.
    Computed once per loaded model.
    """
    cached = getattr(model, "_rouge_eog_ids", None)
    if cached is not None:
        return cached
    vocab = model._model.vocab
    ids = [
        token
        for token in range(model.n_vocab())
        if llama_vocab_is_eog(vocab, token)
    ]
    model._rouge_eog_ids = ids
    return ids


class _MinTokensMask:
    """Mask every stop token until min_tokens were generated.

    Used for fixed-length measurement runs: llama.cpp still stops on the
    <|im_end|> stop string and on any EOG token even when only the EOS token
    is masked, so the mask covers all EOG ids plus the token ids of every
    configured stop string, and the string-stop check is disabled.
    """

    def __init__(self, min_tokens: int, token_ids: set[int]):
        self.min_tokens = min_tokens
        self.token_ids = sorted(token_ids)
        self.prompt_tokens: int | None = None

    def __call__(self, input_ids, scores):
        if self.prompt_tokens is None:
            self.prompt_tokens = len(input_ids)
        if len(input_ids) - self.prompt_tokens < self.min_tokens:
            for token_id in self.token_ids:
                scores[token_id] = -np.inf
        return scores


class TokenCountRequest(BaseModel):
    prompt: str
    engine: str
    system_prompt: str = "You are a helpful AI assistant. Answer concisely."
    reserved_output_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=MAX_REQUESTED_TOKENS)
    safety_margin_tokens: int = Field(default=DEFAULT_SAFETY_MARGIN_TOKENS, ge=0, le=512)


def select_engine(engine: str):
    model = int4_engine if engine == "INT4" else int8_engine if engine == "INT8" else None
    if model is None:
        raise HTTPException(status_code=400, detail="Engine must be INT4 or INT8")
    return model


@app.post("/token-count")
async def token_count(req: TokenCountRequest):
    select_engine(req.engine)  # 400 on unknown engine, before touching the pool
    formatted_prompt = format_qwen_prompt(req.prompt, req.system_prompt)

    def _run_count():
        model, lock = _acquire_engine_slot(req.engine)
        try:
            return count_formatted_tokens(model, formatted_prompt), model.n_ctx()
        finally:
            lock.release()

    input_tokens, context_size = await asyncio.to_thread(_run_count)
    available = max(0, context_size - input_tokens - req.safety_margin_tokens)
    return {
        "input_tokens": input_tokens,
        "context_size": context_size,
        "safety_margin_tokens": req.safety_margin_tokens,
        "available_output_tokens": available,
        "reserved_output_tokens": req.reserved_output_tokens,
        "fits": available >= req.reserved_output_tokens,
    }

# 7. Generation Endpoint with Request Traceability 
@app.post("/generate")
async def generate(req: PromptRequest):
    start_time = time.time()

    model = select_engine(req.engine)
    formatted_prompt = format_qwen_prompt(req.prompt, req.system_prompt)
    input_tokens = count_formatted_tokens(model, formatted_prompt)
    try:
        budget = calculate_token_budget(
            input_tokens=input_tokens,
            requested_max_tokens=req.max_tokens,
            context_size=model.n_ctx(),
        )
    except ContextWindowExceeded as exc:
        raise HTTPException(
            status_code=413,
            detail={
                "message": str(exc),
                "input_tokens": exc.input_tokens,
                "context_size": exc.context_size,
                "safety_margin_tokens": exc.safety_margin_tokens,
            },
        ) from exc

    def _run_completion():
        model, lock = _acquire_engine_slot(req.engine)
        sampling = {}
        if req.temperature is not None:
            sampling["temperature"] = req.temperature
        if req.seed is not None:
            sampling["seed"] = req.seed
        processors = []
        stop_sequences = QWEN_STOP_SEQUENCES
        if req.min_tokens > 0:
            stop_ids = set(_eog_token_ids(model))
            stop_ids.add(int(model.token_eos()))
            for text in QWEN_STOP_SEQUENCES:
                ids = model.tokenize(
                    text.encode("utf-8"), add_bos=False, special=True
                )
                if len(ids) == 1:
                    stop_ids.add(int(ids[0]))
            processors.append(_MinTokensMask(req.min_tokens, stop_ids))
            # Length is enforced by max_tokens + the mask; a textual stop
            # would end the run early and defeat the fixed-length comparison.
            stop_sequences = []
        try:
            if req.reset_cache:
                model.reset()
            # The perf counters are cumulative per context; reset them under
            # the engine lock so the delta belongs to this request only.
            llama_perf_context_reset(model.ctx)
            completion = model.create_completion(
                prompt=formatted_prompt,
                max_tokens=budget.effective_max_tokens,
                stop=stop_sequences,
                grammar=_compiled_grammar(req.grammar) if req.grammar else None,
                logits_processor=(
                    LogitsProcessorList(processors) if processors else None
                ),
                **sampling,
            )
            perf = llama_perf_context(model.ctx)
            timings = {
                "prompt_n": int(perf.n_p_eval),
                "prompt_ms": float(perf.t_p_eval_ms),
                "predicted_n": int(perf.n_eval),
                "predicted_ms": float(perf.t_eval_ms),
            }
            return completion, timings
        finally:
            lock.release()

    response, timings = await asyncio.to_thread(_run_completion)
    latency = round(time.time() - start_time, 4)
    
    if should_log_request(req.baseline_mode):
        append_capped_row(
            REQUEST_LOG,
            REQUEST_FIELDS,
            {
                "timestamp": round(time.time(), 2),
                "request_id": req.request_id,
                "baseline_mode": req.baseline_mode,
                "engine": req.engine,
                "latency_seconds": latency,
            },
        )
        
    usage = response.get("usage", {})
    return {
        "response": response["choices"][0]["text"],
        "latency_seconds": latency,
        "input_tokens": usage.get("prompt_tokens", budget.input_tokens),
        "generated_tokens": usage.get("completion_tokens", 0),
        "max_tokens_used": budget.effective_max_tokens,
        "context_size": budget.context_size,
        # llama.cpp's own prefill/decode breakdown (prompt_n, prompt_ms,
        # predicted_n, predicted_ms) so measurement scripts do not have to
        # infer prefill and decode speed from two end-to-end runs.
        "timings": timings,
    }

# 8. Synchronous Telemetry Endpoint (For Gating)
@app.get("/telemetry")
async def get_telemetry():
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return {
        "free_vram_mb": info.free // (1024 ** 2),
        "total_vram_mb": info.total // (1024 ** 2),
        "wattage_w": pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
        "temperature_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    }

"""
air_agent.py
A safe, self-contained LLM wrapper for AirGPT.

Features:
- Lazy model initialization (to avoid immediate OOM/KILL at import)
- Compatibility helper that tries different kwarg names for different LLM clients
- DummyLLM fallback when the real model cannot be loaded
- Exports:
    - llm(messages, **kwargs)  -> generic callable used by agent_server.py
    - generate_from_messages(messages, **kwargs) -> canonical generator used internally/tests
- Configurable via environment variables:
    - LLAMA_MODEL_PATH: path to GGUF / model file
    - LLAMA_CTX_SIZE: context window (default 2048)
    - LLAMA_THREADS: number of threads to use (default 4)
    - FORCE_DUMMY_LLM: if set to "1", always use DummyLLM
"""

import os
import sys
import traceback
from typing import List, Dict, Any, Optional

# Logging helper (simple)
def _log(*args, **kwargs):
    print("[air_agent]", *args, **kwargs)

# Configuration via env
LLAMA_MODEL_PATH = os.environ.get("LLAMA_MODEL_PATH", "models/qwen3-8B-gemini-2.5-pro-distill_Q4_K_M.gguf")
LLAMA_CTX_SIZE = int(os.environ.get("LLAMA_CTX_SIZE", 2048))
LLAMA_THREADS = int(os.environ.get("LLAMA_THREADS", 4))
FORCE_DUMMY = os.environ.get("FORCE_DUMMY_LLM", "") == "1"

# Internal state for lazy init
_model_instance = None
_model_init_error: Optional[str] = None

###############################################################################
# Compatibility helper: call different types of LLM wrappers gracefully
###############################################################################
import inspect

def _call_llm_model_compat(llm_model, prompt: str, n_predict: int = 256, temperature: float = 0.0, stream: bool = False, **extra):
    """
    Try to call the provided llm_model with a prompt string, using several
    possible argument names. Return whatever the client returns.

    The function attempts the common parameter names across wrappers:
      - n_predict (legacy)
      - max_new_tokens
      - max_tokens
      - n_tokens
      - temperature
      - stream (some wrappers accept stream=True)
    """
    # If object is actually a callable instance, prefer calling that
    call_kwargs = {}
    call_kwargs.update(extra or {})

    # Compose possible argument sets to try in order (more permissive last)
    attempts = [
        {"n_predict": n_predict, "temperature": temperature, "stream": stream},
        {"max_new_tokens": n_predict, "temperature": temperature, "stream": stream},
        {"max_tokens": n_predict, "temperature": temperature, "stream": stream},
        {"n_tokens": n_predict, "temperature": temperature},
        {"max_new_tokens": n_predict, "temperature": temperature},
        {"temperature": temperature},
        {},
    ]

    # Try calling wrapper in multiple ways
    # Some wrappers are classes with __call__(prompt, **kwargs)
    # Some expect a single string and return string/dict or streaming generator
    for attempt in attempts:
        kwargs_try = {}
        kwargs_try.update(call_kwargs)
        kwargs_try.update(attempt)
        try:
            # If object has __call__ and it's not a class type, call it
            if hasattr(llm_model, "__call__") and callable(llm_model):
                try:
                    return llm_model(prompt, **kwargs_try)
                except TypeError:
                    # try next attempt
                    pass
            # try common named methods
            for meth_name in ("generate", "invoke", "create", "complete", "chat", "call"):
                fn = getattr(llm_model, meth_name, None)
                if callable(fn):
                    try:
                        return fn(prompt, **kwargs_try)
                    except TypeError:
                        pass
        except Exception as e:
            # If client raised something, bubble up after trying other attempts
            last_exc = e
            # continue trying other argument sets
            continue

    # If we reach here, try a last-ditch direct call with just prompt
    try:
        if callable(llm_model):
            return llm_model(prompt)
    except Exception:
        pass

    # Nothing worked — raise informative error
    raise RuntimeError("Could not call the LLM model with known signatures. "
                       "Ensure you have a supported wrapper (llama_cpp.Llama, langchain llama wrapper, etc.)")

###############################################################################
# Dummy fallback LLM (keeps server alive and enables pipeline testing)
###############################################################################
class DummyLLM:
    """Tiny fallback that returns deterministic responses for testing."""
    def __call__(self, prompt_or_messages, **kwargs):
        try:
            if isinstance(prompt_or_messages, (list, tuple)):
                last = ""
                if len(prompt_or_messages) > 0:
                    last_item = prompt_or_messages[-1]
                    if isinstance(last_item, dict):
                        last = last_item.get("content", "")
                    else:
                        last = str(last_item)
                return {"text": f"DummyLLM reply. (real model unavailable). Last input (truncated): {last[:200]}"}
            # If a prompt string
            return {"text": "DummyLLM reply. (real model unavailable)."}
        except Exception:
            return {"text": "DummyLLM reply (error)."}

###############################################################################
# Lazy loader for the real local model (llama-cpp-python Llama or similar)
###############################################################################
def get_llm_model():
    """
    Lazy-initialize and return the real LLM model instance.
    If initialization fails (raises exception or is otherwise unavailable),
    store the error and return DummyLLM() instead.
    """
    global _model_instance, _model_init_error

    if _model_instance is not None:
        return _model_instance

    if FORCE_DUMMY:
        _log("FORCE_DUMMY_LLM set -> using DummyLLM.")
        _model_instance = DummyLLM()
        return _model_instance

    # If a previous initialization failed, return dummy to avoid repeated crashes
    if _model_init_error is not None:
        _log("Previous model init failed; returning DummyLLM.")
        return DummyLLM()

    # Try to import llama-cpp-python lazily (so import doesn't happen at module import)
    try:
        from llama_cpp import Llama  # may raise if not installed
        _log(f"Attempting to initialize Llama model at path: {LLAMA_MODEL_PATH}")
        # Initialize with conservative defaults to reduce memory footprint
        try:
            _model_instance = Llama(
                model_path=LLAMA_MODEL_PATH,
                n_ctx=LLAMA_CTX_SIZE,
                n_threads=LLAMA_THREADS,
            )
            _log("Llama model initialized successfully (lazy).")
            return _model_instance
        except Exception as e:
            # Save the formatted traceback to _model_init_error
            tb = traceback.format_exc()
            _model_init_error = tb
            _log("Failed to initialize Llama model. Falling back to DummyLLM.")
            _log(tb)
            _model_instance = DummyLLM()
            return _model_instance

    except Exception as e:
        tb = traceback.format_exc()
        _model_init_error = tb
        _log("llama-cpp-python (Llama) not available or import failed. Falling back to DummyLLM.")
        _log(tb)
        _model_instance = DummyLLM()
        return _model_instance

###############################################################################
# Message -> prompt conversion utilities
###############################################################################
def messages_to_prompt(messages: List[Dict[str, Any]]) -> str:
    """
    Convert a list of chat messages (role/content dicts) to a string prompt.
    This formatting is intentionally simple; it can be adapted to the model's chat template.
    """
    if not messages:
        return ""
    out_lines = []
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role", "user")
            content = m.get("content", "")
        else:
            role = "user"
            content = str(m)
        out_lines.append(f"{role.upper()}:\n{content}\n")
    return "\n".join(out_lines)

###############################################################################
# Primary generator function — returns a dictionary {'text': ...}
###############################################################################
def generate_from_messages(messages: List[Dict[str, Any]], n_predict: int = 256, temperature: float = 0.0, stream: bool = False, **kwargs) -> Dict[str, Any]:
    """
    Compose prompt from messages and call underlying model (or DummyLLM on failure).
    Always returns a dict {'text': <string>} (safe for agent_server.py parsing).
    """
    prompt = messages_to_prompt(messages) if isinstance(messages, (list, tuple)) else str(messages)
    model = get_llm_model()

    # Try compatibility helper if model exists
    try:
        # Use the compatibility helper to call the model. It will attempt
        # various keyword names across different wrappers.
        out = _call_llm_model_compat(model, prompt, n_predict=n_predict, temperature=temperature, stream=stream, **kwargs)
    except Exception as e:
        # If compatibility helper fails, try minimal call(s) and normalize results.
        _log("Primary model call via compat helper failed:", repr(e))
        try:
            # Try a few direct call forms
            try:
                out = model(prompt, max_new_tokens=n_predict, temperature=temperature)
            except TypeError:
                out = model(prompt, max_tokens=n_predict, temperature=temperature)
        except Exception as e2:
            _log("Direct model call attempts failed. Returning Dummy reply. Errors:", repr(e2))
            return {"text": f"Model call failed: {str(e2)[:400]}"}

    # Normalize output into {'text': ...}
    try:
        # If dict with 'text'
        if isinstance(out, dict):
            if "text" in out:
                return {"text": out["text"]}
            if "content" in out:
                return {"text": out["content"]}
            if "choices" in out and isinstance(out["choices"], (list, tuple)) and len(out["choices"]) > 0:
                first = out["choices"][0]
                if isinstance(first, dict) and "text" in first:
                    return {"text": first["text"]}
            # fallback: stringified dict
            return {"text": str(out)}
        # If plain string
        elif isinstance(out, str):
            return {"text": out}
        else:
            # might be a generator (streaming)
            try:
                chunks = []
                for chunk in out:
                    if isinstance(chunk, dict) and "text" in chunk:
                        chunks.append(chunk["text"])
                    else:
                        chunks.append(str(chunk))
                return {"text": "".join(chunks)}
            except Exception:
                return {"text": str(out)}
    except Exception as e:
        _log("Error normalizing model output:", repr(e))
        return {"text": "Error normalizing model output."}

###############################################################################
# Exported llm callable for agent_server.py (wrapper forwards to generate_from_messages)
###############################################################################
def _llm_export(messages, **kwargs):
    """
    Generic exported function named `llm` used by other scripts. Accepts the same
    messages format as generate_from_messages.
    """
    return generate_from_messages(messages, **kwargs)

# Export for other modules to import
llm = _llm_export

###############################################################################
# Optional small CLI smoke test (only runs when executed directly)
###############################################################################
if __name__ == "__main__":
    # If run manually, do a small generation test but handle heavy init gracefully.
    print("air_agent.py executed directly. Running a small smoke test...")
    sample_msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say hello briefly."}
    ]
    try:
        resp = generate_from_messages(sample_msgs, n_predict=32)
        print("SMOKE RESULT:", resp)
    except Exception as e:
        print("SMOKE ERROR:", repr(e))
        if _model_init_error:
            print("Model init traceback (truncated):")
            print(_model_init_error[:2000])

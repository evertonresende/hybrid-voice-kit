"""Shared lazy ONNX Runtime CPU session builder for commercial TTS loaders."""

from pathlib import Path
from typing import Any


def open_cpu_session(model_path: str | Path, threads: int = 1) -> Any:
    """Validate ``model_path`` and ``threads`` and open a CPU ONNX Runtime session."""
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"model file not found: {model_file}")

    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(model_file),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

"""Backend implementations. k3s-only: vLLM is the single backend."""

from .base import Backend, BackendType, detect_platform
from .vllm import VllmBackend

__all__ = [
    "Backend",
    "BackendType",
    "VllmBackend",
    "detect_platform",
    "get_backend",
]


def get_backend(
    backend_type: BackendType | str | None = None,
    active_state: dict[str, object] | None = None,
) -> Backend:
    """Return the vLLM-in-k3s backend.

    The stack is k3s-only, so vLLM is the sole backend. ``backend_type`` is
    accepted for call-site compatibility but only ``vllm`` is valid.

    Args:
        backend_type: Must be ``vllm`` / ``BackendType.VLLM`` / None.
        active_state: Unused; kept for call-site compatibility.
    """
    if isinstance(backend_type, str):
        backend_type = BackendType(backend_type)
    if backend_type not in (None, BackendType.VLLM):
        raise ValueError(f"unsupported backend {backend_type!r}: the stack is k3s vLLM-only")
    return VllmBackend(active_state=active_state)

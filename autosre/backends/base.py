"""Base backend interface. k3s-only: vLLM is the single backend."""

import os
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import ClassVar


class BackendType(Enum):
    """Available backend types. The stack is k3s vLLM-only."""

    VLLM = "vllm"


def detect_platform() -> BackendType:
    """The only backend is vLLM-in-k3s."""
    return BackendType.VLLM


class Backend(ABC):
    """Abstract base class for inference backends."""

    name: ClassVar[str] = "base"
    description: ClassVar[str] = "Base backend"

    # Default API port
    api_port: ClassVar[int] = 8080

    # Default model configurations
    models: ClassVar[dict[str, str]] = {}
    default_model: ClassVar[str] = ""

    def __init__(self, active_state: dict[str, object] | None = None) -> None:
        """Initialize the backend.

        Args:
            active_state: Accepted for call-site compatibility; unused in k3s
                mode (state lives in the cluster, not on the host).
        """
        self._active_state = active_state

    def get_api_url(self) -> str:
        """Get the full API base URL. Overridden by concrete backends."""
        return f"http://localhost:{self.api_port}"

    @abstractmethod
    def check_requirements(self) -> tuple[bool, list[str]]:
        """Check if requirements are met for this backend.

        Returns:
            Tuple of (success, list of missing requirements)
        """
        pass

    @abstractmethod
    def setup(self, force: bool = False, **kwargs: object) -> bool:
        """Set up the backend environment.

        Returns:
            True if setup was successful
        """
        pass

    @abstractmethod
    def status(self) -> dict[str, object]:
        """Get the current status of the backend."""
        pass

    @abstractmethod
    def get_claude_env(self) -> dict[str, str]:
        """Get environment variables for Claude Code."""
        pass

    @abstractmethod
    def get_claude_model_arg(self, model: str) -> str:
        """Get the model ID to pass via claude --model."""
        pass

    @abstractmethod
    def is_healthy(self) -> bool:
        """Check if the backend is ready to serve."""
        pass

    def get_model_id(self, model_key: str) -> str:
        """Get the full model ID from a short key."""
        return self.models.get(model_key, model_key)

    @property
    def data_dir(self) -> Path:
        """Get the data directory (XDG compliant)."""
        xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        data_dir = xdg_data / "autosre"
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir

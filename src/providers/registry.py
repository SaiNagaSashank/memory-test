"""Explicit registration and construction of memory provider implementations."""

from collections.abc import Mapping
from inspect import isabstract, iscoroutinefunction

from .base import MemoryProvider, ProviderError
from .models import ProviderConfig


class UnknownProviderError(ProviderError):
    """The requested provider has no registered implementation."""


class DuplicateProviderError(ProviderError):
    """A registration attempted to replace an existing provider."""


class ProviderRegistry:
    """Registry populated explicitly during application startup."""

    def __init__(self) -> None:
        self._implementations: dict[str, type[MemoryProvider]] = {}

    def register(self, name: str, implementation: type[MemoryProvider]) -> None:
        """Register a concrete adapter under an exact, case-sensitive name."""
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError("provider name must be nonempty and have no surrounding whitespace")
        if name in self._implementations:
            raise DuplicateProviderError(f"provider already registered: {name}")
        if not isinstance(implementation, type) or not issubclass(implementation, MemoryProvider):
            raise TypeError("provider implementation must inherit from MemoryProvider")
        if isabstract(implementation):
            raise TypeError("provider implementation must be concrete")
        for operation in MemoryProvider.__abstractmethods__:
            if not iscoroutinefunction(getattr(implementation, operation)):
                raise TypeError(f"provider operation must be asynchronous: {operation}")
        if implementation.reset is not MemoryProvider.reset:
            raise TypeError("provider must implement _reset_scope and inherit reset")
        self._implementations[name] = implementation

    def list_providers(self) -> tuple[str, ...]:
        """Return the registered names in sorted order."""
        return tuple(sorted(self._implementations))

    def _implementation(self, name: str) -> type[MemoryProvider]:
        try:
            return self._implementations[name]
        except KeyError:
            raise UnknownProviderError(f"unknown provider: {name}") from None

    def validate_config(
        self, name: str, config: ProviderConfig | Mapping[str, object]
    ) -> ProviderConfig:
        """Validate the scope, selected provider identity and adapter settings."""
        implementation = self._implementation(name)
        validated = ProviderConfig.model_validate(config)
        if validated.provider_name != name:
            raise ValueError("configuration provider name must match the selected provider")
        implementation.validate_config(validated)
        return validated

    def get_provider(
        self, name: str, config: ProviderConfig | Mapping[str, object]
    ) -> MemoryProvider:
        """Construct a validated provider instance. The caller initializes it."""
        validated = self.validate_config(name, config)
        return self._implementation(name)(validated)


provider_registry = ProviderRegistry()


def get_provider(name: str, config: ProviderConfig | Mapping[str, object]) -> MemoryProvider:
    """Construct a provider from the application's default registry."""
    return provider_registry.get_provider(name, config)


def register_mem0_provider() -> None:
    """Register the Mem0 adapter explicitly for ingestion callers."""
    from .mem0_provider import Mem0Provider

    if "mem0" not in provider_registry.list_providers():
        provider_registry.register("mem0", Mem0Provider)


def register_graphiti_provider() -> None:
    """Register the Graphiti native episode ingestion adapter."""
    from .graphiti_provider import GraphitiProvider

    if "graphiti" not in provider_registry.list_providers():
        provider_registry.register("graphiti", GraphitiProvider)

from .cognee_provider import CogneeProvider
from .registry import provider_registry
if 'cognee' not in provider_registry.list_providers():
    provider_registry.register('cognee', CogneeProvider)

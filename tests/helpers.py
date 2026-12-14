"""Test-only model injection; production creates ModelClient directly."""
from riemann_rua.core.models.client import ModelClient


def gateway_for(artifacts, model_config):
    class ConfiguredClient(ModelClient):
        def __init__(self, *args, **kwargs):
            kwargs.pop("artifacts", None)
            kwargs.pop("model_config", None)
            super().__init__(*args, artifacts=artifacts, model_config=model_config, **kwargs)
    return ConfiguredClient

from pkgutil import extend_path as _extend_path
__path__ = _extend_path(__path__, __name__)

"""Model definitions for LTX-2."""

from ltx_core.model.model_protocol import ModelConfigurator, ModelType

__all__ = [
    "ModelConfigurator",
    "ModelType",
]

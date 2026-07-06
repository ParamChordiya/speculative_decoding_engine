"""Model abstraction layer (Block 1): SpecModel implementations + registry."""
from spec_decode.models.hf_model import HFModel
from spec_decode.models.pair import build_pair
from spec_decode.models.quantized_model import QuantizedModel
from spec_decode.models import registry

__all__ = ["HFModel", "QuantizedModel", "build_pair", "registry"]

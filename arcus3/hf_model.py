"""Transformers custom-code loader for Alpha 3 model packages."""

from functools import wraps

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from .depth import CapacityDepthGate, FullDepthGate
from .depth_selection import validate_capacity
from .routing import SelectiveExperts


class Alpha3Config(LlamaConfig):
    model_type = "alpha3_selective_experts"

    def __init__(
        self,
        selected_layers=None,
        depth_enabled=False,
        depth_capacity=1.0,
        added_parameters_dtype="inherit",
        arcus_release=None,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        default_layers = [3, 7, 11, 15, 19, 23]
        self.selected_layers = default_layers if selected_layers is None else selected_layers
        if self.selected_layers != default_layers:
            raise ValueError("unsupported Alpha 3 architecture")
        if type(depth_enabled) is not bool:
            raise ValueError("depth_enabled must be boolean")
        if depth_enabled and depth_capacity != 1.0:
            raise ValueError("model packages require full depth")
        if added_parameters_dtype not in ("inherit", "float32"):
            raise ValueError("unsupported added-parameter dtype")
        self.depth_enabled = depth_enabled
        self.depth_capacity = depth_capacity
        self.added_parameters_dtype = added_parameters_dtype
        # Keep the on-disk field name used by existing Alpha 3 packages.
        self.arcus_release = {} if arcus_release is None else arcus_release


class Alpha3ForCausalLM(LlamaForCausalLM):
    config_class = Alpha3Config

    @classmethod
    def _load_pretrained_model(cls, model, *args, **kwargs):
        # Transformers 4.46 passes a legacy dtype into the loader. Let each
        # destination parameter preserve its constructed dtype instead.
        if model.config.added_parameters_dtype == "float32" and "dtype" in kwargs:
            kwargs["dtype"] = None
        return super()._load_pretrained_model(model, *args, **kwargs)

    def __init__(self, config):
        super().__init__(config)
        self._experimental_depth_capacity = 1.0
        for index in config.selected_layers:
            self.model.layers[index].mlp = SelectiveExperts(
                self.model.layers[index].mlp
            )
            block = self.model.layers[index].mlp
            if config.depth_enabled:
                block.depth_gate = FullDepthGate(
                    block.router.in_features,
                    block.router.weight.device,
                    config.depth_capacity,
                )
            if config.added_parameters_dtype == "float32":
                block.experts[1].float()
                block.router.float()
                if config.depth_enabled:
                    block.depth_gate.float()

    def set_experimental_depth_capacity(self, capacity: float):
        """Set a runtime-only FFN capacity on an idle model. Use 1.0 to restore full depth."""
        capacity = validate_capacity(capacity)
        if capacity < 1.0:
            if not self.config.depth_enabled:
                raise ValueError("Experimental capacity requires a model with depth gates enabled")
            if self.training:
                raise ValueError("Experimental capacity requires eval mode")
        if capacity == self._experimental_depth_capacity:
            return self

        replacements = []
        for index in self.config.selected_layers:
            block = self.model.layers[index].mlp
            gate = block.depth_gate
            if type(gate) not in (FullDepthGate, CapacityDepthGate) or gate.weight.is_meta:
                raise ValueError("Experimental capacity requires loaded Alpha depth gates")
            if capacity == 1.0:
                replacement = FullDepthGate(gate.weight.shape[1], gate.weight.device)
            else:
                replacement = CapacityDepthGate(
                    gate.weight.shape[1], gate.weight.device, capacity
                )
            replacement.to(dtype=gate.weight.dtype)
            replacement.load_state_dict(gate.state_dict())
            replacement.train(self.training)
            replacements.append((block, replacement))

        for block, replacement in replacements:
            block.depth_gate = replacement
        self._experimental_depth_capacity = capacity
        return self

    @wraps(LlamaForCausalLM.forward)
    def forward(self, input_ids=None, *args, **kwargs):
        if self._experimental_depth_capacity == 1.0:
            return super().forward(input_ids, *args, **kwargs)
        if self.training:
            raise ValueError("Experimental capacity requires eval mode")
        if args:
            raise ValueError("Pass experimental capacity inputs other than input_ids by keyword")
        if (
            kwargs.get("use_cache")
            or kwargs.get("past_key_values") is not None
            or kwargs.get("cache_position") is not None
        ):
            raise ValueError("Experimental capacity requires a full sequence with no KV cache")

        mask = kwargs.get("attention_mask")
        if mask is not None:
            embeddings = kwargs.get("inputs_embeds")
            shape = input_ids.shape if input_ids is not None else (
                None if embeddings is None else embeddings.shape[:2]
            )
            if mask.ndim != 2 or mask.shape != shape or not bool((mask == 1).all()):
                raise ValueError("Experimental capacity requires unpadded sequences")

        kwargs["use_cache"] = False
        with torch.no_grad():
            return super().forward(input_ids, **kwargs)

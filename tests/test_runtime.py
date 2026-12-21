import math
import unittest


class RuntimeTests(unittest.TestCase):
    def test_depth_gates(self):
        import torch
        from arcus3.depth import CapacityDepthGate, FullDepthGate, ReducedDepthGate

        hidden = torch.tensor([[[2.0, 0.0], [-2.0, 0.0]]])
        full = FullDepthGate(2, "cpu")
        self.assertTrue(torch.equal(full(hidden), hidden))
        self.assertEqual(full.last_observation["executed_slots"], 2)

        reduced = ReducedDepthGate(2, "cpu", threshold=0.5)
        with torch.no_grad():
            reduced.weight[0, 0] = 10
        self.assertEqual(reduced.decisions(hidden).tolist(), [[True, False]])

        # All three scorers run even when a caller converts the model's weights.
        half_hidden = hidden.to(torch.bfloat16)
        budget = CapacityDepthGate(2, "cpu", 0.5).to(torch.bfloat16)
        self.assertTrue(torch.equal(full.to(torch.bfloat16)(half_hidden), half_hidden))
        self.assertEqual(reduced.to(torch.bfloat16).decisions(half_hidden).tolist(), [[True, False]])
        self.assertEqual(budget.decisions(half_hidden).tolist(), [[True, False]])

    def test_capacity_selector_matches_baby_prefix_budget(self):
        import torch
        from arcus3.depth_selection import select_capacity

        def reference_row(row, capacity):
            budget = max(1, int(capacity * len(row) + 1.0 - 1e-9))
            accepted = 0
            result = []
            for index, score in enumerate(row):
                rank = sum(earlier > score for earlier in row[:index])
                keep = rank < math.ceil(capacity * (index + 1)) and accepted < budget
                result.append(keep)
                accepted += keep
            return result

        rows = [
            [0.2, 0.1, 0.5, 0.3, 0.3, 0.0, 0.4],
            [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
            [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0],
        ]
        scores = torch.tensor(rows)
        for capacity in (0.01, 0.25, 0.5, 0.75, 0.9, 1.0):
            with self.subTest(capacity=capacity):
                kept = select_capacity(scores, capacity)
                self.assertEqual(kept.dtype, torch.bool)
                self.assertEqual(kept.tolist(), [reference_row(row, capacity) for row in rows])
        for invalid in (True, 0.0, 1.1, float("nan")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                select_capacity(scores, invalid)

    def test_capacity_selector_has_fixed_length_causality(self):
        import torch
        from arcus3.depth_selection import select_capacity

        scores = torch.tensor([[0.2, 0.3, 0.1, 0.5, 0.4]])
        changed = scores.clone()
        changed[:, 3:] = 0.99
        self.assertTrue(torch.equal(
            select_capacity(scores, 0.25)[:, :3],
            select_capacity(changed, 0.25)[:, :3],
        ))
        # The final slot budget depends on sequence length, even for tied scores.
        self.assertEqual(select_capacity(torch.zeros(1, 2), 0.5).tolist(), [[True, False]])
        self.assertEqual(select_capacity(torch.zeros(1, 3), 0.5).tolist(), [[True, True, False]])

    def test_selective_experts_routes_each_token_once(self):
        import torch
        from torch import nn
        from arcus3.routing import SelectiveExperts

        class Expert(nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.gate_proj = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    self.gate_proj.weight.copy_(torch.eye(2) * scale)

            def forward(self, value):
                return self.gate_proj(value)

        block = SelectiveExperts(Expert(1.0))
        with torch.no_grad():
            block.experts[1].gate_proj.weight.copy_(torch.eye(2) * 2)
            block.router.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
        hidden = torch.tensor([[[2.0, 1.0], [-2.0, 1.0]]])
        output = block(hidden)
        self.assertTrue(torch.equal(output[0, 0], hidden[0, 0]))
        self.assertTrue(torch.equal(output[0, 1], hidden[0, 1] * 2))
        self.assertEqual(block.last_counts, [1, 1])
        self.assertEqual(
            set(block.state_dict()),
            {
                "experts.0.gate_proj.weight",
                "experts.1.gate_proj.weight",
                "router.weight",
            },
        )

    def test_reduced_gates_bypass_skipped_expert_work(self):
        import torch
        from torch import nn
        from arcus3.depth import CapacityDepthGate, ReducedDepthGate
        from arcus3.routing import SelectiveExperts

        class Expert(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.Linear(2, 2, bias=False)

            def forward(self, value):
                return self.gate_proj(value)

        block = SelectiveExperts(Expert()).eval()
        block.depth_gate = CapacityDepthGate(2, "cpu", 0.5)
        hidden = torch.tensor([[[2.0, 1.0], [-2.0, 1.0], [1.0, 3.0], [-1.0, 3.0]]])
        routed_sizes = []
        expert_sizes = []
        block.router.register_forward_pre_hook(
            lambda _router, inputs: routed_sizes.append(inputs[0].shape[0])
        )
        for expert in block.experts:
            expert.register_forward_pre_hook(
                lambda _expert, inputs: expert_sizes.append(inputs[0].shape[0])
            )

        with torch.no_grad():
            block.experts[0].gate_proj.weight.copy_(torch.eye(2))
            block.experts[1].gate_proj.weight.copy_(torch.eye(2) * 2)
            block.router.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
            delta = block(hidden)
            self.assertTrue(torch.equal(
                delta, torch.tensor([[[2.0, 1.0], [-4.0, 2.0], [0.0, 0.0], [0.0, 0.0]]])
            ))
            self.assertEqual(routed_sizes, [2])
            self.assertEqual(expert_sizes, [1, 1])
            self.assertEqual(block.last_counts, [1, 1])
            self.assertEqual(block.depth_gate.last_observation["executed_slots"], 2)
            self.assertEqual(block.depth_gate.last_observation["skipped_slots"], 2)
            self.assertEqual(block.depth_gate.last_observation["requested_capacity"], 0.5)
            self.assertEqual(block.depth_gate.last_observation["realized_capacity"], 0.5)

            block.depth_gate = ReducedDepthGate(2, "cpu", threshold=1.0)
            delta = block(hidden)
            self.assertTrue(torch.equal(delta, torch.zeros_like(hidden)))
            self.assertEqual(routed_sizes, [2])
            self.assertEqual(expert_sizes, [1, 1])
            self.assertEqual(block.last_counts, [0, 0])

    def test_config_rejects_architecture_drift(self):
        try:
            from arcus3.hf_model import Alpha3Config
        except ModuleNotFoundError as error:
            if error.name == "transformers":
                self.skipTest("transformers is not installed")
            raise
        with self.assertRaises(ValueError):
            Alpha3Config(selected_layers=[0])
        with self.assertRaises(ValueError):
            Alpha3Config(depth_enabled=True, depth_capacity=0.5)
        config = Alpha3Config(arcus_release={"model": "Alpha 3.2.2"})
        self.assertEqual(config.arcus_release["model"], "Alpha 3.2.2")

    def test_tiny_transformers_model_constructs_and_runs(self):
        try:
            import torch
            from arcus3.hf_model import Alpha3Config, Alpha3ForCausalLM
        except ModuleNotFoundError as error:
            if error.name == "transformers":
                self.skipTest("transformers is not installed")
            raise
        config = Alpha3Config(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=24,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            depth_enabled=True,
        )
        model = Alpha3ForCausalLM(config).eval()
        tokens = torch.tensor([[1, 2, 3, 4]])
        expected_state = {key: value.clone() for key, value in model.state_dict().items()}
        expected_config = model.config.to_dict()
        with torch.no_grad():
            result = model(tokens, use_cache=False)
        self.assertEqual(tuple(result.logits.shape), (1, 4, 32))
        self.assertEqual(
            sum(hasattr(layer.mlp, "router") for layer in model.model.layers), 6
        )

        model.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            model.set_experimental_depth_capacity(0.5)
        model.eval()
        with torch.no_grad():
            model.set_experimental_depth_capacity(0.5)
            reduced = model(tokens, attention_mask=torch.ones_like(tokens))
            self.assertIsNone(reduced.past_key_values)
            for index in model.config.selected_layers:
                block = model.model.layers[index].mlp
                self.assertEqual(sum(block.last_counts), 2)
                self.assertEqual(block.depth_gate.last_observation["skipped_slots"], 2)
            self.assertTrue(torch.isfinite(reduced.logits).all())
            self.assertEqual(model.config.to_dict(), expected_config)
            self.assertEqual(set(model.state_dict()), set(expected_state))
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, expected_state[key]), key)

            for kwargs in (
                {"use_cache": True},
                {"past_key_values": (), "use_cache": False},
                {"attention_mask": torch.tensor([[1, 1, 1, 0]]), "use_cache": False},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    model(tokens, **kwargs)

            model.set_experimental_depth_capacity(1.0)
            restored = model(tokens, use_cache=False)
        self.assertTrue(torch.equal(result.logits, restored.logits))


if __name__ == "__main__":
    unittest.main()

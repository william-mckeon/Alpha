"""Show capacity routing across a tiny Alpha 3 model on synthetic CPU input."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from arcus3.hf_model import Alpha3Config, Alpha3ForCausalLM


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = Alpha3ForCausalLM(
        Alpha3Config(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=24,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            depth_enabled=True,
        )
    ).eval()
    blocks = [model.model.layers[index].mlp for index in model.config.selected_layers]
    tokens = torch.arange(1, 21).unsqueeze(0)

    with torch.no_grad():
        for block in blocks:
            block.depth_gate.weight[0, 0] = 1.0
            block.router.weight[:, 0] = torch.tensor([1.0, -1.0])
            block.experts[1].down_proj.weight.mul_(1.5)

        print("Synthetic CPU example. FFN slots are counted across six routed blocks.")
        print("Capacity   Kept  Skipped  Keep rate  Expert 0  Expert 1")
        for capacity in (1.0, 0.25, 0.50, 0.75, 0.90):
            model.set_experimental_depth_capacity(capacity)
            model(tokens, use_cache=False)
            observations = [block.depth_gate.last_observation for block in blocks]
            kept = sum(row["executed_slots"] for row in observations)
            skipped = sum(row["skipped_slots"] for row in observations)
            expert_0 = sum(block.last_counts[0] for block in blocks)
            expert_1 = sum(block.last_counts[1] for block in blocks)
            print(
                f"{capacity:>8.2f} {kept:>6} {skipped:>8}"
                f" {kept / (kept + skipped):>10.1%} {expert_0:>9} {expert_1:>9}"
            )


if __name__ == "__main__":
    main()

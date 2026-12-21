# MoDE in Alpha 3

**Mixture-of-Depths-and-Experts (MoDE)** combines two decisions inside a
feed-forward block. Mixture-of-Depths (MoD) decides which tokens execute it.
Mixture-of-Experts (MoE) sends each executing token to one expert.

Alpha replaces six feed-forward blocks in SmolLM2's 24-layer decoder. The
selected blocks are in layers 4, 8, 12, 16, 20, and 24, counted from one.
Each block starts with the donor expert and a second expert initialized from
its copy. Dense causal attention precedes the feed-forward decision in every
layer. [Model provenance](../MODEL_PROVENANCE.md)

```mermaid
flowchart LR
    A["Dense attention for all tokens"] --> D{"Depth gate"}
    D -->|Keep| R["Top-1 expert router"]
    R --> E0["Expert 0"]
    R --> E1["Expert 1"]
    E0 --> S["Feed-forward output at original position"]
    E1 --> S
    D -->|Skip| Z["Zero feed-forward output"]
    S --> O["Add to the residual stream"]
    Z --> O
```

## Three depth behaviors

| Depth behavior | Which tokens execute an expert? | Where it is used |
| --- | --- | --- |
| Full depth | Every token. The depth gate records scores, and the expert router chooses one expert per token. | The released Alpha 3.2.2 checkpoint and its benchmark results. |
| Capacity budget | Baby Arcus's ranked selector retains candidates in sequence order up to a capacity budget. The retained fraction depends on scores and rounding. | The public runtime's opt-in experiment. |
| Fixed threshold | Every token whose score meets a fixed threshold. The resulting keep rate depends on the input. | Alpha's separate reduced-depth research path. |

In capacity mode, the rank of each token is the number of earlier tokens
with strictly greater scores. A token becomes a candidate when its rank
is below the budget for its position. The budget at one-based position
`t` is `ceil(capacity × t)`. The selector keeps the first candidates up
to the sequence budget, `ceil(capacity × sequence length)`. Equal scores
do not increase rank, and retained candidates keep their order.
The actual number of retained tokens can be below the budget.
[Depth selection implementation](../arcus3/depth_selection.py)

Each retained token gets the selected expert's output at its original
position. A skipped token adds zero from the feed-forward block, so it
keeps its residual state and still passes through attention and subsequent
layers. [Expert dispatch implementation](../arcus3/routing.py)

## Follow the implementation

| Function | Role |
| --- | --- |
| [`Alpha3ForCausalLM.__init__()`](../arcus3/hf_model.py) | Wraps the six feed-forward blocks and constructs the configured full-depth gates. |
| [`Alpha3ForCausalLM.set_experimental_depth_capacity()`](../arcus3/hf_model.py) | Selects capacity mode on a model with depth gates. A capacity of 1.0 restores full depth. |
| [`CapacityDepthGate.decisions()`](../arcus3/depth.py) | Scores tokens, selects a keep mask, and records the requested capacity and realized keep rate. |
| [`select_capacity()`](../arcus3/depth_selection.py) | Computes prefix ranks and applies the sequence budget. |
| [`SelectiveExperts.forward()`](../arcus3/routing.py) | Runs the existing top-1 router and expert dispatch on the retained tokens, then scatters the outputs. |
| [`ReducedDepthGate.decisions()`](../arcus3/depth.py) | Shows the separate fixed-threshold rule. |

## Exercise capacity mode

From the repository root, run the demo with the project dependencies
installed. It constructs a tiny Alpha model with synthetic CPU weights and
shows the full-depth baseline beside capacities 0.25, 0.50, 0.75, and 0.90.

```console
python scripts/demo_mode.py
```

The reported slots count selected feed-forward positions across the six
expert blocks. Use the per-expert counts to see how the retained tokens
were dispatched. Quality and latency for a trained checkpoint require
a matched evaluation. [Released checkpoint results](RESULTS.md)

The experimental API applies to an Alpha model created with the local
runtime and configured depth gates. Put it in evaluation mode, call
`model.set_experimental_depth_capacity(0.5)`, and pass an unpadded full
sequence to `model(..., use_cache=False)`. Restore full depth with
`model.set_experimental_depth_capacity(1.0)`. The full-sequence restriction
follows from the total budget. Extending a sequence can increase that budget
and change an earlier token's keep decision, making its cached state stale.

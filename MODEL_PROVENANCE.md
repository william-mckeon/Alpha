# Model provenance

## Initialization

Alpha 3.2 checkpoints were initialized from
`HuggingFaceTB/SmolLM2-1.7B-Instruct`. They preserve the donor tokenizer, chat
template, and configured 8,192-token context window.

## Architecture

Alpha 3.2 adapts the Arcus **Mixture-of-Depths-and-Experts (MoDE)** design to
SmolLM2. Mixture-of-Depths (MoD) controls whether a token executes a selected
feed-forward block when skipping is enabled. Mixture-of-Experts (MoE) selects
the feed-forward expert for each token that executes the block.

The Alpha 3.2 checkpoints have 2,013,403,142 total parameters. The architecture
contains a 1,711,376,384-parameter donor backbone and 302,026,758 added expert,
router, and depth-gate parameters. Six feed-forward blocks use two experts with
token-local top-1 routing. Alpha 3.2.2 uses full depth (capacity 1.0).
Its depth gates record scores with zero skipped feed-forward slots. See the
[loader](arcus3/hf_model.py) and [depth gate implementation](arcus3/depth.py).

The public runtime's opt-in capacity mode ports the inference selection rule
from Baby Arcus and the earlier BoeNet research. It compares each depth score
with scores in its prefix and caps the number of selected positions. Alpha's
fixed-threshold research gate instead compares each token's score with a
constant, yielding a keep rate that can vary with the input. Both experimental
gates use Alpha's existing top-1 expert dispatch for their retained tokens.
The published Alpha 3.2.2 package and its benchmark use full depth.
[MoDE architecture guide](docs/MODE_ARCHITECTURE.md)

## Adaptation disclosure

Alpha 3.2 checkpoints were adapted using additional data. The additional
dataset and preparation process are not released. This disclosure does not
claim that Alpha used, reconstructed, or reproduced the donor's original
training corpus.

Public model packages exclude raw and processed training records, dataset
manifests, teacher outputs, optimizer and RNG state, private logs, credentials,
and resumable campaign state.

## Evaluation scope

Published scores describe the named checkpoint and protocol only. They do not
establish broad capability, safety, or long-context quality. Some developmental
tests use small cohorts, and the full benchmark protocol uses prompts shorter
than the configured 8,192-token model context.

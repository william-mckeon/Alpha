# Alpha 3

**Maintainer:** William Mckeon

Alpha 3 is an experimental **2.01B-parameter language model** built on
`HuggingFaceTB/SmolLM2-1.7B-Instruct`. It adapts Arcus's
**Mixture-of-Depths-and-Experts (MoDE)** design to a donor backbone. This
repository shares the inference code, model cards, and evaluation results.

## Architecture

MoDE combines two routing decisions in selected feed-forward blocks.

- **Mixture-of-Depths (MoD)** controls whether a token executes the block when
  depth skipping is enabled.
- **Mixture-of-Experts (MoE)** chooses which expert processes a token that
  executes the block.

Alpha 3.2 keeps the donor tokenizer, chat template, and configured
**8,192-token context**. The model has 24 decoder layers. In layers **4, 8, 12,
16, 20, and 24**, the feed-forward block contains the original expert and a
second expert initialized from a copy. A learned router sends each token to
one of the two experts in each of those six layers. The other 18 layers use
the donor feed-forward structure.

The **2,013,403,142** total parameters include **1,711,376,384** in the
donor backbone and **302,026,758** in the added experts, routers, and depth
gates. **Alpha 3.2.2 runs at full depth (capacity 1.0).** Its depth gates
record scores, and every token runs its selected expert in each modified block.

The public runtime includes an experimental capacity mode derived from Baby
Arcus. Its depth gate ranks token scores against earlier positions and limits
the number of tokens that reach the expert router. The router then chooses one
expert for each retained token. Attention still runs for every token.
[Architecture and source map](docs/MODE_ARCHITECTURE.md)

## Try MoDE on CPU

Run the demonstration from the repository root with the project dependencies
installed. It constructs a tiny Alpha model with synthetic weights on CPU.

```console
python scripts/demo_mode.py
```

The demo compares full depth with capacities 0.25, 0.50, 0.75, and 0.90. It
reports executed and skipped feed-forward slots, counts for each expert, and
the actual fraction of slots executed. These counts show how the routing
works. The Alpha benchmark scores below come from full-depth evaluation.

## Benchmark results

The comparison below uses the selected **Alpha 3.2.2 checkpoint at 20,000,230
adaptation input tokens** and the **donor-derived zero-update control** under
the same pinned evaluation protocol. The Alpha checkpoint used full depth.

| Benchmark | Zero-update control | Alpha 3.2.2 at 20M | Change (pp) |
| --- | ---: | ---: | ---: |
| ARC-Challenge | 40.27% | 42.41% | +2.14 |
| HellaSwag | 65.59% | 66.21% | +0.62 |
| MMLU-Pro | 18.29% | 18.68% | +0.39 |
| PIQA | 74.76% | 74.32% | −0.44 |
| GSM8K | 48.90% | 47.16% | −1.74 |
| IFEval strict | 46.58% | 53.23% | +6.65 |
| BBH | 32.61% | 32.53% | −0.08 |

Strict IFEval showed the largest gain at **6.65 percentage points**.
ARC-Challenge rose **2.14 points**, while GSM8K fell **1.74 points**.
The checkpoints had different adaptation exposure, so this comparison cannot
isolate the effect of expert routing. The benchmark used **2,048-token prompts**.

See the [full evaluation](docs/RESULTS.md) for earlier checkpoints,
developmental checks, and evaluation limits.

## Loading a model package

Alpha model repositories contain custom Transformers code. Review that code
before opting in to `trust_remote_code`. To load [Alpha 3.2.2](https://huggingface.co/Islanderintel/Alpha-3.2.2), set `HF_REPO_ID` to its Hugging Face repository ID (the `owner/model` part of the link).

```python
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = os.environ["HF_REPO_ID"]
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype="auto",
    device_map="auto",
)
```

Loading the weights requires access to the model package.

## Public-source boundary

The public tree intentionally excludes datasets, dataset construction and
selection code, training and teacher-cache pipelines, raw prompts, local agent
records, checkpoints, optimizer state, credentials, and private operational
logs. See [PUBLICATION_BOUNDARY.md](PUBLICATION_BOUNDARY.md) and run:

```console
python scripts/audit_public_tree.py
python -m unittest discover -s tests -v
```

Alpha 3 checkpoints were initialized from SmolLM2-1.7B-Instruct and adapted
using additional data. The additional dataset and its preparation process are
not released. This work does not claim to reproduce the donor's original
training corpus. See [MODEL_PROVENANCE.md](MODEL_PROVENANCE.md).

## License

Source code in this repository is licensed under Apache-2.0. Model weights and
third-party assets may carry their own terms. See [NOTICE](NOTICE).

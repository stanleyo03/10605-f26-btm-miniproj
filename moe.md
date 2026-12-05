# Mixture of expert MLPs

## Overview and hypothesis

This method builds one causal language model from the provided generalist and four domain experts.
It shares the generalist's embeddings, attention, layer normalization, and output head. In selected
blocks, it replaces the generalist MLP with four domain MLPs and a learned router. The default uses
blocks 6 through 11 (zero-based): the final six blocks of the 12-block GPT.

The hypothesis is that keeping separate MLP weights can preserve domain knowledge that parameter
averaging loses. The router selects a useful MLP from the token's context. This is a hypothesis to
test, not a measured result. The implementation does not contain four complete GPT models.

Expert IDs are fixed throughout construction, training, and loading:

| ID | Expert | Training file |
| --- | --- | --- |
| 0 | math | `pool/math.bin` |
| 1 | code | `pool/code.bin` |
| 2 | medicine | `pool/medicine.bin` |
| 3 | history/travel | `pool/history.bin` |

## Architecture and one forward pass

```text
Token IDs [B, T]
    -> generalist token + position embeddings [B, T, 768]
    -> generalist blocks 0-5
    -> blocks 6-11, each containing:
         generalist attention and residual connection
         generalist layer normalization
         linear router (768 -> 4 scores) for each token
         selected expert MLP (768 -> 3072 -> 768)
         residual connection
    -> generalist final layer normalization and muP scaling
    -> tied generalist output head [B, T, 50257]
```

At routed block i, let x be the incoming hidden states:

1. `h = x + attention(layer_norm_1(x))`
2. `z = layer_norm_2(h)`
3. `scores = router(z)`
4. `expert_id = argmax(scores)` for each token
5. `output = h + expert[expert_id](z)`

The router and selected expert receive the same normalized hidden state z. The selected expert
is only the MLP from the original expert's block i. It does not start from token embeddings and
does not output vocabulary predictions. Each routed block has its own independent router.

The implementation flattens batch and token dimensions, groups tokens by expert ID, evaluates each
nonempty group, and restores token order. Every token uses exactly one expert. Empty groups do not
run an MLP. There is no output probability weighting, capacity limit, token dropping, or top-2 routing.
All four experts can run within one batch, but each processes only its assigned tokens.

Attention remains causal. Routing uses a single token's current hidden state, which can contain
only the current and preceding input tokens. There is no sequence-wide pooling or batch-dependent
normalization. The model predicts the next token at each position. It has no KV cache or generation
loop; official evaluation processes complete windows in parallel.

## Initialization and parameter budget

`build_model()` reads the generalist configuration, including muP fields. It copies all shared
weights from the generalist and each expert MLP from the same block depth. Source configurations
must match. Token embeddings and the output head remain tied. Routers start with normally
distributed weights (standard deviation 0.01) and zero biases, under a fixed random seed.

For hidden size C, a supplied MLP has `8*C*C + 5*C` parameters: two matrices and their biases.
At C=768 this is 4,722,432 parameters. Four MLPs replace one at each routed block, so each routed
block adds three MLPs plus a `C -> 4` router. Six routed blocks add 85,022,232 parameters.
With the code's 2048-position GPT configuration, the total is 210,248,472 parameters (about 210M).
The build and training logs record actual counts from the loaded configuration.

Top-1 execution keeps active matrix weights close to the original GPT, plus the small routers.
Run the official evaluator to obtain its active-parameter estimate and causality check. Its
`valid` flag does not enforce the 150M active limit. The builder rejects a total count above 300M.
Frozen parameters still count toward both storage and active use when executed.

## Training objectives and gradient paths

Each sequence is sampled uniformly from one of the four pools. It uses a random window of
context length + 1 tokens. Inputs and targets are shifted by one token. Its pool index supplies
the domain target for every token and every router. Domain labels are never model inputs.

### Stage 1: routers only

Freeze every supplied weight. Train only the router linear layers using cross-entropy between
their four scores and the pool domain. The loss is averaged over routed layers, sequences, and
positions. The vocabulary head is not computed in this stage. Thus this stage's training loss
is domain classification loss, NOT next-token loss, and cannot be compared to a dev language loss.

Routing remains predicted during training. The labels do not force tokens through the matching
expert. Later routers therefore see representations produced by the current upstream routers.

### Stage 2: optional joint training

Unfreeze all weights and optimize:

`loss = next_token_cross_entropy + router_weight * domain_router_cross_entropy`

The default router weight is 0.1. An ordinary `argmax` has no gradient through the selected expert
index. Therefore next-token loss updates shared weights and selected expert MLPs, but does not
directly update router weights. Router weights receive gradients from domain loss. In this stage,
domain loss can also update the shared and selected-expert representations used by later routers.
There is no straight-through estimator or differentiable mixture of expert outputs.

The matching pool-domain MLP is a simple supervised target. It is not necessarily the best MLP for
every token. In particular, early tokens can lack enough information to identify a domain, and
windows can cross document boundaries. These are limitations to discuss in the report.

Both stages use AdamW with the supplied muP optimizer groups, betas (0.9, 0.95), gradient clipping
at norm 1, bf16 forward autocast, and fp32 loss calculations. Each stage has a new optimizer and
linear warmup followed by decay toward zero. The LR options are base rates before group `lr_mult`.
Warmup is capped at the number of steps in that stage. A short smoke run can thus be entirely warmup.
Gradient accumulation gives an effective batch of 32 by default, with micro-batches of 2.

The seed controls router initialization and data sampling. Joint sampling resets to `seed + 1` at
the stage boundary; router sampling uses `seed`. No strict cross-device deterministic guarantee
is made. Verify reproducibility on the required GPU and software version.

## Commands

Run from the repository root on EC2 after downloading the release and activating PyTorch 2.10.0.
Use a new output directory for every run. Outputs are not overwritten and training is not resumable.

Build and score an untrained router baseline:

```bash
python solutions/build_moe.py --out runs/moe_untrained --seed 0
python code/create_submission.py runs/moe_untrained --batch 2
```

Train only routers (the default):

```bash
python solutions/train_moe.py --out runs/moe_routers --router-steps 100
python code/create_submission.py runs/moe_routers --batch 2
```

Train routers, then all model weights, in one reproducible recipe:

```bash
python solutions/train_moe.py --out runs/moe_joint --router-steps 100 --joint-steps 200
python code/create_submission.py runs/moe_joint/router_only --batch 2
python code/create_submission.py runs/moe_joint --batch 2
```

The second command scores the saved stage-1 model; the third scores the final joint model.
The two-stage command always starts from the provided models, not a previous experiment's weights.
With the same seed and settings, its router stage is also the same recipe as a routers-only run.

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--layers` | `6 7 8 9 10 11` | Zero-based routed blocks; others stay dense |
| `--router-steps` | 100 | Router-only optimizer updates; 0 skips stage 1 |
| `--joint-steps` | 0 | Joint optimizer updates; 0 skips stage 2 |
| `--router-lr` | 0.001 | Router-stage base peak learning rate |
| `--lr` | 0.0003 | Joint-stage base peak learning rate |
| `--router-weight` | 0.1 | Domain-loss coefficient in the joint stage; must be positive |
| `--batch-size` | 32 | Sequences per optimizer update |
| `--micro-batch` | 2 | Sequences per forward pass |
| `--warmup` | 20 | Warmup updates per stage |
| `--weight-decay` | 0.3816 | Base decay before muP group adjustments |
| `--seed` | 0 | Initialization and sampling seed |
| `--log-every` | 10 | Steps between metric records |

First use a small test such as `--router-steps 2 --joint-steps 2 --batch-size 2 --micro-batch 1`.
Then time a longer pilot. Sparse dispatch in plain PyTorch has indexing and synchronization costs;
do not assume it runs as fast as the dense baseline. Lower `--micro-batch` if memory is insufficient.
The final recipe must fit the course's two-hour limit. No run duration is guaranteed by this code.

## Outputs and routing diagnostics

| File | Purpose |
| --- | --- |
| `model.pt` | fp32 weights, architecture config, expert order, and routed block indices |
| `model_def.py` | Copied model definition and loader; imports only provided `gpt` and PyTorch |
| `settings.json` | Training arguments and domain order |
| `train.log` | Stage descriptions, losses, and completion metrics |
| `metrics.jsonl` | Logged step losses and routing counts |
| `training_complete.json` | Completion marker, stage times, recipe time, tokens, GPU, parameter count |
| `router_only/` | Stage-1 checkpoint, loader, settings, and log when both stages run |
| `submission.log` | Produced separately by the official evaluator |

Check for `training_complete.json` before treating a training run as complete. A failed joint run
may still leave a completed router-only checkpoint. Its settings describe the planned full recipe;
the subdirectory and log identify the stage actually saved. There is no optimizer-state checkpoint.

Each fp32 model is approximately 0.84 GB. The joint run saves both stages, so allow roughly 1.7 GB
plus temporary checkpoint space. Tied weights share storage in the saved checkpoint.

In `metrics.jsonl`, `route_counts` has shape `[routed layers, true domain, selected expert]`.
It covers only the optimizer step at that record (all its micro-batches), not the entire log interval.
These training counts describe the routes before that step's weight update. Rows need not be balanced
in an individual batch. The router-only `lm_loss` field is null.

For a separate dev routing diagnostic:

```bash
python solutions/inspect_moe.py runs/moe_joint --windows 8
```

This writes `routing_dev.json` with per-domain, per-layer counts, fractions, and matching-domain
accuracy. It uses the first 8 non-overlapping windows per domain by default. Use `--windows 0` for
all windows. Labels only categorize the output; they do not affect routing. This command performs
no training and reports no official language-model score. Sampled routing accuracy may differ from
full-dev accuracy and is not a substitute for next-token loss.

## Report checklist and limits

Suggested comparisons are the generalist, untrained MoE, routers-only MoE, and joint-trained MoE.
Also compare against a generalist trained on the same pools with a matched compute budget.
Changing step count alone is an ablation, not a separate method.

Report mean and per-domain dev cross-entropy, perplexity, loss difference from the control, total
and active parameters, training A10G-hours, and complete recipe time. Training time in the completion
record is the sum of stage loops. Recipe time also includes model construction, pool loading, and
checkpoint saving. Evaluation is a separate command and is not included. No performance result is
claimed here; fill the report with measured outputs from EC2.

Inspect routing counts for expert collapse or poor domain separation. High domain accuracy does
not prove low language loss. Shared generalist attention can produce states different from those
the expert MLPs saw during their original training. Joint training may repair this mismatch, but can
also reduce specialization. The domain supervision is a design choice, not proof of optimal routing.

Dev is used only for evaluation and selection. Only pool data trains the model. Inference requires
neither external domain labels nor source checkpoints. Keep `train_moe.py`, `build_moe.py`, and
`moe_model_def.py` with your final recipe, plus the supplied `code/`. The official evaluator remains
unchanged. Per-window bootstrap intervals are not implemented and still need separate report work.

## Code map and verification

| Module | Responsibility |
| --- | --- |
| `solutions/moe_model_def.py` | Sparse dispatch, model forward pass, checkpoint loader |
| `solutions/build_moe.py` | Source-weight copying, output packaging, untrained baseline |
| `solutions/train_moe.py` | Pool sampling, domain loss, training stages, metric logs |
| `solutions/inspect_moe.py` | Dev routing counts without training |
| `tests/test_moe.py` | Small CPU checks, including dispatch, gradients, saving, and causality |

Run `python -m unittest discover -s tests`. These checks use tiny synthetic models. They do not
replace full checkpoint evaluation, GPU memory measurement, or A10G timing.

# Block-mixing experiments

## High-level method and hypothesis

The method combines complete transformer blocks from the provided models into one dense GPT.
Unlike MoE, the source choice is fixed when the checkpoint is built. Every input uses the same
12 blocks. Unlike parameter averaging, each selected block keeps one model's original weights.

The hypothesis is that expert blocks contain useful domain information that can transfer into a
shared model. The initial evaluation measures compatibility without training. Fine-tuning then
tests whether pool training can repair incompatibility between adjacent blocks. These are proposed
explanations to test; this document does not claim measured improvements.

## Construction, search, and commands

These scripts select the source model for each block. They do not reorder block depths.
The generalist supplies token/position embeddings, final normalization, and the tied output head.
An expert supplies a complete block: attention, MLP, and both layer normalizations.

    A: all 12 blocks come from randomly selected experts
    B: first 6 blocks come from experts; last 6 remain generalist
    C: first 6 remain generalist; last 6 come from experts

The default plan has 5 distinct selections per test (15 models). Each trial uses the same expert
source list across A, B, and C. Selection is uniform with replacement: a domain can supply several
blocks, and not every domain must occur in a candidate. All blocks stay at their original depth.

Run these commands from the repository root on EC2, with the assignment environment activated:

    python solutions/block_mix_search.py plan --out runs/block_mix
    python solutions/block_mix_search.py run --out runs/block_mix

The plan command only writes plan.json. The run command builds and evaluates each candidate,
then ranks all candidates. It uses code/create_submission.py without changing official evaluation.
It does NOT fine-tune any candidate. Allow about 4 GB for the 15 untrained checkpoints.

For separate stages:

    python solutions/block_mix_search.py build --out runs/block_mix
    python solutions/block_mix_search.py evaluate --out runs/block_mix --batch 4
    python solutions/block_mix_search.py summarize --out runs/block_mix

Successful builds are reused. To also reuse completed scores for unchanged checkpoints:

    python solutions/block_mix_search.py run --out runs/block_mix --resume

Use --batch 1 if evaluation runs out of GPU memory. Evaluation runs in a separate process for each
model. A failed evaluation can be restarted with --resume. An interrupted build with incomplete
files requires a new output directory (or manual removal of that incomplete candidate directory).
Use a new --out when changing the plan's --seed or --count; pass these options at every stage.
If you change evaluator code or dev data, omit --resume to obtain fresh scores.

Outputs:

    plan.json                        all block-source recipes
    A_00/ ... C_04/                   model.bin, model_def.py, recipe.json, train.log, submission.log
    summary.csv                      ranked losses, perplexity, parameter counts, evaluation times
    winners.json                     best eligible candidate per test, with scores
    winners/A.json, B.json, C.json    small recipes for rebuilding the selected candidates

Winners are selected by mean dev loss. Invalid/non-finite results and active counts over 150M are
excluded. Winner recipes are exported only after all candidates have scores. Review summary.csv
before choosing what to train. You can also use any candidate's recipe.json as --recipe.

Fine-tune one selected candidate at a time, in a NEW output directory:

    python solutions/block_mix_finetune.py --recipe runs/block_mix/winners/A.json --out runs/block_mix_ft_A
    python code/create_submission.py runs/block_mix_ft_A

Repeat with B.json and C.json and separate output directories. Defaults match the starter's 200
steps, batch size 32, micro-batch 4, and peak learning rate 3e-4. Options include --steps, --lr,
--warmup, --batch-size, --micro-batch, --weight-decay, and --seed. Use the same training settings
and seed for paired comparisons. All parameters are trained on a uniform mixture of pool/.
No extra MLP is added. The generalist blocks in B/C are initial values, not frozen weights.

Fine-tuning reconstructs the selected model from models/ and the JSON source list, then trains.
It never loads search-produced weights. For a final recipe, include the selected JSON (settings)
with block_mix.py, block_mix_finetune.py, and gpt_model_def.py. The provided code/ is also required.
Measure this complete recipe on the specified A10G instance; choose steps that fit the two-hour
limit. training_complete.json records training time and recipe time including model construction,
data loading, and saving. A run without that marker did not finish; its model.bin can still be the
untrained model. Evaluation is a separate command and its time is not included in that marker.

Module responsibilities:

    solutions/block_mix.py            deterministic plans, block copying, checkpoint saving
    solutions/block_mix_search.py     staged search, official evaluation, CSV summary, winner selection
    solutions/block_mix_finetune.py   pool sampling and the training loop

Small CPU checks (no released model files required):

    python -m unittest discover -s tests -p "test_block_mix.py"

The official evaluator still reports aggregate losses only. Per-window bootstrap analysis for
the report is not implemented by this experiment runner.

## Details for the report

The search uses Python's seeded random generator. For each trial it draws 12 expert IDs uniformly
with replacement. It rejects a draw if its first-half or last-half assignment duplicates an earlier
trial. This gives five distinct candidates within A, B, and C, and paired choices across the tests.
The stored plan is the authoritative record of the chosen blocks. This is source selection, not a
permutation of block depth or a requirement to use every expert equally often.

The builder copies all tensors whose names start with `transformer.h.i.` from the chosen source.
This includes attention, MLP, both layer normalizations, and their biases. All non-block tensors
remain generalist. It checks that source architectures and muP settings match. The saved original
format retains muP and restores tied token/output weights through the supplied loader.

All candidates have the original architecture and parameter count. Their forward pass and active
parameter count are the same as the dense baseline. No expert selection occurs during inference.

Fine-tuning optimizes ordinary next-token cross-entropy over a uniform mixture of the four pools.
Each sequence uses a random contiguous window, with targets shifted by one token. It updates all
weights with AdamW, the original muP groups, bf16 forward autocast, fp32 cross-entropy, gradient
clipping at norm 1, and a linear warmup/decay schedule. It does not use dev tokens for gradients.
The fine-tuning seed is independent of the source-selection seed. With the same training seed and
settings, candidates receive the same sampled windows.

Select the minimum valid mean dev loss separately within each five-candidate test. Record every
candidate's loss, not only the winners. Best-of-five selection can overfit dev and does not establish
that the selected architecture is generally best. The three selected candidates can then be compared
before and after training. Include an unchanged generalist and a comparably trained generalist to
separate gains from block selection from gains due to additional pool training.

The search writes per-domain cross-entropy and arithmetic mean domain loss. `summary.csv` perplexity
is exp(mean loss), the geometric mean of the domain perplexities. Evaluation seconds measure the
official evaluator subprocess, including model loading and checks. Build time is in each build.json;
training and total recipe times are in the fine-tuned model's training_complete.json. Convert seconds
to hours by dividing by 3600, and state whether a comparison includes construction or evaluation.

The final recipe uses the selected small JSON source list and the original provided checkpoints.
It does not rerun the 15-candidate search and does not consume previously trained weights. Exploration
time and final-recipe time are separate quantities. Benchmark the complete final recipe on the
required A10G, with the exact step count and settings you will submit.

For each method, report per-domain and mean losses, perplexity, paired differences and bootstrap
intervals, parameter counts, and compute. Also report unsuccessful combinations and sensitivity
to source choice. Do not describe a hypothesized repair or improvement as observed until you have
the before/after measurements. The search's five random assignments are variations of one method,
not five distinct methods.

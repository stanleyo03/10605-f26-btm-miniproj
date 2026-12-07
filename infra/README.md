# Experiment infrastructure

Runs experiment queues in parallel on several g5.xlarge instances (AWS profile `cmu10605`, settings in
`config.sh`), and brings the results back for the report.

## Workflow

```bash
infra/ec2.sh bake                              # once (~30-40 min): torch 2.10.0 + models/ + pool/ baked into an AMI
infra/ec2.sh fanout infra/queues/r0_*.txt      # one instance per queue file, named btm-<queue>
infra/ec2.sh status                            # instances + each queue's progress / failures
infra/ec2.sh pull                              # results/ and runs/*/*.log back to this machine
python3 code/results_table.py                  # report table with paired bootstrap CIs
infra/ec2.sh terminate --all                   # when finished (stopped instances still pay for disk)
```

- **Queue file** (`infra/queues/<name>.txt`): one shell command per line, run from the repo root, `#` for
  comments. Use names without dots or colons. Each queue writes to `results/<name>/`: `logs/NN.log` per
  command, `status.tsv` (exit codes, seconds), and `results.jsonl` + `windows/*.npz` from `fast_eval.py`.
- **Code** is rsynced from your working tree on every `fanout`/`run`, uncommitted changes included; each
  result records the commit (`-dirty` if there were uncommitted changes).
- **Auto-stop**: when an instance's last queue ends it stops itself after `AUTO_STOP_MIN` (30) minutes.
  Its disk is kept: `infra/ec2.sh start NAME`, then `pull`.
- **More work on a live instance**: `infra/ec2.sh run btm-r1_merge infra/queues/r1_more.txt`.
- **Launch failures** (`VcpuLimitExceeded`) mean the account's GPU quota is full: fanout starts what it
  can and lists the queues it skipped.

## Evaluating in experiment scripts

```python
import fast_eval                                         # code/ on sys.path
model = fast_eval.model_from_params(header, merged, "cuda")
fast_eval.record("A2-seed-lam0.50", fast_eval.evaluate(model), config={"lam": 0.5}, train_hours=0.0)
quick = fast_eval.evaluate(model, max_windows=32)        # quick estimate inside a training loop
```

Name results by experiment (`A2-...`, `B1-...`) so `results_table.py 'A2-*'` gives one report table.

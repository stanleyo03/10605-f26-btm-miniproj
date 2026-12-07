#!/usr/bin/env bash
# Runs ON the instance, inside tmux (ec2.sh run / fanout start it):
#
#   bash infra/run_queue.sh infra/queues/<name>.txt     # run the queue's commands one after another
#   bash infra/run_queue.sh --status                    # progress of every queue on this instance
#
# A queue file holds one shell command per line, run from the repository root; blank lines and lines
# starting with # are skipped. A failing command is recorded and the queue moves on. Each command sees
#   QUEUE_NAME    the queue file's name without .txt
#   RESULTS_DIR   results/<queue name>/  (code/fast_eval.py records results there)
#   CODE_VERSION  the git commit pushed by ec2.sh (with -dirty if there were uncommitted changes)
# Outputs: results/<queue>/logs/NN.log per command, status.tsv (n, exit code, seconds, command),
# progress (one line), DONE at the end. When no other queue is running, the instance then stops itself
# after AUTO_STOP_MIN minutes (default 30, "off" to keep it running).
set -uo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = --status ]; then
  shopt -s nullglob
  for d in results/*/; do
    q=$(basename "$d")
    [ -f "$d/progress" ] || continue
    fails=$(awk -F'\t' '$2 != 0' "$d/status.tsv" 2>/dev/null | wc -l | tr -d ' ')
    alive=$(tmux has-session -t "=$q" 2>/dev/null && echo running || echo idle)
    printf '    %-24s %-8s %s  (failed: %s)\n' "$q" "$alive" "$(cat "$d/progress")" "$fails"
  done
  shutdown_at=$(cat /run/systemd/shutdown/scheduled 2>/dev/null | sed -n 's/^USEC=//p')
  [ -n "$shutdown_at" ] && echo "    stops itself at $(date -d "@$((shutdown_at / 1000000))" '+%H:%M %Z')"
  exit 0
fi

QUEUE=${1:?usage: run_queue.sh QUEUE_FILE | --status}
[ -f "$QUEUE" ] || { echo "no such queue: $QUEUE" >&2; exit 1; }
# shellcheck disable=SC1090
source ~/venv/bin/activate

export QUEUE_NAME; QUEUE_NAME=$(basename "$QUEUE" .txt)
export RESULTS_DIR="$PWD/results/$QUEUE_NAME"
export CODE_VERSION; CODE_VERSION=$(cat .code_version 2>/dev/null || echo unknown)
mkdir -p "$RESULTS_DIR/logs"
rm -f "$RESULTS_DIR/DONE"
: > "$RESULTS_DIR/status.tsv"
cp "$QUEUE" "$RESULTS_DIR/queue.txt"

COMMANDS=()
while IFS= read -r line; do COMMANDS+=("$line"); done < <(sed -e 's/^[[:space:]]*//' "$QUEUE" | grep -v -e '^#' -e '^$')
total=${#COMMANDS[@]}
for i in "${!COMMANDS[@]}"; do
  k=$((i + 1)); cmd=${COMMANDS[$i]}
  echo "$k/$total running: $cmd" > "$RESULTS_DIR/progress"
  start=$(date +%s)
  bash -c "$cmd" > "$RESULTS_DIR/logs/$(printf %02d "$k").log" 2>&1 < /dev/null
  rc=$?
  printf '%s\t%s\t%s\t%s\n' "$k" "$rc" "$(( $(date +%s) - start ))" "$cmd" >> "$RESULTS_DIR/status.tsv"
done
echo "$total/$total done" > "$RESULTS_DIR/progress"
touch "$RESULTS_DIR/DONE"

others=$(tmux ls -F '#S' 2>/dev/null | grep -vx "$QUEUE_NAME" | wc -l | tr -d ' ')
if [ "${AUTO_STOP_MIN:-30}" != off ] && [ "$others" = 0 ]; then
  sudo shutdown -h "+${AUTO_STOP_MIN:-30}" "btm queue $QUEUE_NAME finished"
fi

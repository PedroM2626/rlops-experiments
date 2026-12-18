#!/bin/bash
# Reproduce the compute_gae off-by-one probe.
#
# The probe never writes into the study's results/: it copies the study sources to
# a scratch workspace, sets PPO_GAE_MODE there, and brings
# back only CSVs into probe_gae/data/.
#
# usage: run_probe.sh <cartpole|lunarlander> [python]
#   needs the study's own deps (torch, gymnasium; box2d for LunarLander)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDY="$(dirname "$HERE")"
PY="${2:-python}"
ENVIRONMENT="${1:-cartpole}"

case "$ENVIRONMENT" in
  cartpole)    ENV_ID=CartPole-v1;     SCALE=0.1 ;;
  lunarlander) ENV_ID=LunarLander-v3;  SCALE=0.4 ;;
  *) echo "environment must be cartpole|lunarlander" >&2; exit 2 ;;
esac

# override to extend the sample, e.g. SEEDS="15 16 17" bash run_probe.sh lunarlander
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9 10 11 12 13 14}"

mkdir -p "$HERE/workspace"
WORK="$(mktemp -d "$HERE/workspace/run.XXXXXXXX")"
export PPO_RESULTS_DIR="$WORK/results"
run_arm () {                        # $1 = A|B
  local arm="$1"
  local output="$WORK/results"
  if [ "$arm" = B ]; then output="$WORK/canonical"; fi

  for seed in $SEEDS; do
    "$PY" train_cleanrl_torch.py --env "$ENV_ID" --seed "$seed" --mode cleanrl \
        --timesteps-scale "$SCALE" >"$WORK/train_${arm}_${seed}.log" 2>&1 \
      && echo "ok   $arm seed=$seed" || { echo "FAIL $arm seed=$seed"; return 1; }
  done
  if [ "$ENV_ID" = "LunarLander-v3" ]; then
    "$PY" evaluate.py --env "$ENV_ID" >"$WORK/eval_${arm}.log" 2>&1
    cp "$output/tables/eval_rewards_${ENV_ID}.csv" \
       "$HERE/data/ll_eval_rewards_${arm}.csv"
  fi
  for f in "$output"/curves/cleanrl_torch_${ENV_ID}_seed*.csv; do
    seed=$(basename "$f" | sed -E "s/.*_seed([0-9]+)\.csv/\1/")
    tail -n 1 "$f" | awk -v a="$arm" -v s="$seed" -F, \
      '{print a","s","$2","NR}'
  done > "$WORK/finals_${arm}.csv"
}

mkdir -p "$WORK" "$HERE/data"
cp "$STUDY"/*.py "$WORK/"

if [ "$ENV_ID" = "LunarLander-v3" ]; then
  sed -i "s/^N_EVAL_EPISODES = 100/N_EVAL_EPISODES = 200/" "$WORK/config.py"
fi

echo "=== arm A: committed indexing (dones[t + 1]) ==="
PPO_GAE_MODE=legacy run_arm A
export PPO_RESULTS_DIR="$WORK"
PPO_GAE_MODE=canonical run_arm B

echo "finals per arm (arm,seed,final_curve,1):"
cat "$WORK"/finals_*.csv
echo "now run: python analyze.py"

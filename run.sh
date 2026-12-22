#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
export PATH="${CONDA_PREFIX_RM75:-$HOME/miniconda3/envs/isaaclab-3.0.0}/bin:$PATH"
export PYTHONPATH="$root/rigid/source:$root/coupled/source${PYTHONPATH:+:$PYTHONPATH}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p "$root/outputs"
mode=${1:-help}
shift || true
case "$mode" in
  video) cd "$root/coupled"; python scripts/19_render_newton_cycle.py "$@"; cp outputs/{RM75_RJ45_Newton.mp4,cycle.csv} "$root/outputs/" ;;
  replay-cycle) cd "$root"; python rigid/scripts/15_replay_cycle.py "$@" ;;
  cycle) cd "$root"; python -u rigid/scripts/14_train_cycle.py --device cuda:0 --visualizer none "$@" ;;
  touch) cd "$root"; python -u rigid/scripts/12_train_touch.py --device cuda:0 --visualizer none "$@" ;;
  eval) cd "$root/rigid"; python -u scripts/06_eval_policy.py --visualizer none --device cuda:0 --output_dir "$root/outputs" "$@" ;;
  coupled) cd "$root/coupled"; python -u scripts/08_smoke_rl_env.py --visualizer none --device cuda:0 "$@" ;;
  tests) (cd "$root/rigid"; python -m pytest tests -q); (cd "$root/coupled"; python -m pytest tests/unit tests/test_task_contracts.py -q) ;;
  replay) cd "$root"; python rigid/scripts/13_replay_probe.py "$@" ;;
  *) echo "Use video | eval | cycle | replay-cycle | touch | replay | coupled | tests"; exit 2 ;;
esac

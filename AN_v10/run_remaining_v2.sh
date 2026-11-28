#!/usr/bin/env bash
main() {
 set -eu
 cd /root/creativegen
 bash AN_v10/run_stage_v2.sh e25_reuse_check .venv/bin/python AN_v10/experiments/run.py e25
 for stage in e26 e27 e28 e24; do
  bash AN_v10/run_stage_v2.sh "$stage" .venv/bin/python AN_v10/experiments/run.py "$stage"
 done
 bash AN_v10/run_stage_v2.sh controls .venv/bin/python AN_v10/experiments/expand.py controls
 bash AN_v10/run_stage_v2.sh composition_ablation .venv/bin/python AN_v10/experiments/expand.py composition_ablation
 bash AN_v10/run_stage_v2.sh heldout_refs .venv/bin/python AN_v10/experiments/expand.py heldout_refs
 bash AN_v10/run_stage_v2.sh e29 .venv/bin/python AN_v10/experiments/run.py e29
}
main "$@"

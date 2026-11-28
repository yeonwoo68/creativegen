#!/usr/bin/env bash
set -eu
cd /root/creativegen
while [ ! -f AN_v10/logs/pilot.exitcode ]; do sleep 5; done
[ "$(cat AN_v10/logs/pilot.exitcode)" = 0 ] || exit 21
bash AN_v10/run_stage.sh controls .venv/bin/python AN_v10/experiments/expand.py controls
bash AN_v10/run_stage.sh composition_ablation .venv/bin/python AN_v10/experiments/expand.py composition_ablation
bash AN_v10/run_stage.sh heldout_refs .venv/bin/python AN_v10/experiments/expand.py heldout_refs
bash AN_v10/run_stage.sh e29 .venv/bin/python AN_v10/experiments/run.py e29

#!/usr/bin/env bash
set -eu
cd /root/creativegen
while [ ! -f AN_v10/logs/gpu_sanity6.exitcode ]; do sleep 5; done
[ "$(cat AN_v10/logs/gpu_sanity6.exitcode)" = 0 ] || exit 20
bash AN_v10/run_stage.sh unit_final .venv/bin/python AN_v10/tests/test_ops.py
# Core methods are prioritized immediately after cause diagnosis. E24 cannot replace them.
for stage in e23 e25 e26 e27 e28 e24; do
  bash AN_v10/run_stage.sh "$stage" .venv/bin/python AN_v10/experiments/run.py "$stage"
done

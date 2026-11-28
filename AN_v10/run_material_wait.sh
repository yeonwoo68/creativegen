#!/usr/bin/env bash
main() {
 set -eu
 cd /root/creativegen
 while [ ! -f AN_v10/logs/combination_wait.exitcode ]; do sleep 10; done
 test "$(cat AN_v10/logs/combination_wait.exitcode)" = 0
 bash AN_v10/run_stage_v2.sh material_refinement .venv/bin/python AN_v10/experiments/material_refinement.py
}
main "$@"

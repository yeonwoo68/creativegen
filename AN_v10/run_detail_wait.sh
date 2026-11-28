#!/usr/bin/env bash
main() {
 set -eu
 cd /root/creativegen
 while [ ! -f AN_v10/logs/cut_wait.exitcode ]; do sleep 10; done
 test "$(cat AN_v10/logs/cut_wait.exitcode)" = 0
 test "$(cat AN_v10/logs/adjoint_math.exitcode)" = 0
 bash AN_v10/run_stage_v2.sh detail_sanity .venv/bin/python AN_v10/experiments/detail_refine.py sanity
 bash AN_v10/run_stage_v2.sh detail_refinement .venv/bin/python AN_v10/experiments/detail_refine.py experiments
}
main "$@"

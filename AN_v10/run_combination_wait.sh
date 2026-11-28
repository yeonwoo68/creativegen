#!/usr/bin/env bash
main() {
 set -eu
 cd /root/creativegen
 while [ ! -f AN_v10/logs/detail_wait.exitcode ]; do sleep 10; done
 test "$(cat AN_v10/logs/detail_wait.exitcode)" = 0
 bash AN_v10/run_stage_v2.sh combination_development .venv/bin/python AN_v10/experiments/combine_development.py
}
main "$@"

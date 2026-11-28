#!/usr/bin/env bash
main() {
 set -eu
 cd /root/creativegen
 while [ ! -f AN_v10/logs/remaining_v3.exitcode ]; do sleep 5; done
 [ "$(cat AN_v10/logs/remaining_v3.exitcode)" = 0 ] || exit 23
 bash AN_v10/run_stage_v2.sh development_extension .venv/bin/python AN_v10/experiments/development.py
}
main "$@"

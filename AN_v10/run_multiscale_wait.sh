#!/usr/bin/env bash
main() {
 set -eu
 cd /root/creativegen
 while [ ! -f AN_v10/logs/development_wait2.exitcode ]; do sleep 5; done
 [ "$(cat AN_v10/logs/development_wait2.exitcode)" = 0 ] || exit 24
 bash AN_v10/run_stage_v2.sh multiscale1536 .venv/bin/python AN_v10/experiments/multiscale.py --resolution 1536
}
main "$@"

#!/usr/bin/env bash
main() {
 set -eu
 cd /root/creativegen
 while [ ! -f AN_v10/logs/multiscale_wait.exitcode ]; do sleep 5; done
 [ "$(cat AN_v10/logs/multiscale_wait.exitcode)" = 0 ] || exit 25
 bash AN_v10/run_stage_v2.sh cut_controls .venv/bin/python AN_v10/experiments/cut_controls.py
}
main "$@"

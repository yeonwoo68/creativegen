#!/usr/bin/env bash
# Invoke only after all production generation and release storage patch application.
main() {
 set -eu
 cd /root/creativegen
 test -f AN_v10/results/generation_finished.flag
 test "$(cat AN_v10/logs/generalization.exitcode)" = 0
 bash AN_v10/run_stage_v2.sh unit_release .venv/bin/python AN_v10/tests/test_ops.py
 bash AN_v10/run_stage_v2.sh resume_artifacts .venv/bin/python AN_v10/tests/resume_artifacts.py
 bash AN_v10/run_stage_v2.sh evaluate_final .venv/bin/python AN_v10/experiments/evaluate.py
 bash AN_v10/run_stage_v2.sh evaluate_projection .venv/bin/python AN_v10/experiments/evaluate_projection.py
 bash AN_v10/run_stage_v2.sh budget_final .venv/bin/python AN_v10/experiments/budget_summary.py
 bash AN_v10/run_stage_v2.sh composition_summary .venv/bin/python AN_v10/experiments/composition_summary.py
 bash AN_v10/run_stage_v2.sh detail_summary .venv/bin/python AN_v10/reports/detail_summary.py
 bash AN_v10/run_stage_v2.sh derived_assets .venv/bin/python AN_v10/reports/postprocess_assets.py
 bash AN_v10/run_stage_v2.sh multiscale_panels .venv/bin/python AN_v10/reports/multiscale_panels.py
 bash AN_v10/run_stage_v2.sh human_final .venv/bin/python AN_v10/reports/prepare_human.py
 bash AN_v10/run_stage_v2.sh human_package_checks .venv/bin/python AN_v10/reports/check_human_package.py
 bash AN_v10/run_stage_v2.sh print_files .venv/bin/python AN_v10/reports/print_files.py
 bash AN_v10/run_stage_v2.sh protected_final .venv/bin/python AN_v10/audit/verify_protected.py
 bash AN_v10/run_stage_v2.sh integrity_final .venv/bin/python AN_v10/audit/verify_results.py
 bash AN_v10/run_stage_v2.sh completion_audit .venv/bin/python AN_v10/audit/verify_completed_study.py
}
main "$@"

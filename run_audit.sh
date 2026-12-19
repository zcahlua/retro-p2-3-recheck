#!/usr/bin/env bash
# No device selection, backend modifications, network activity, or scheduler submission.
set -euo pipefail
umask 077
refuse_audit() { printf '%s\n' "$*" >&2; exit 2; }
work=/home/data/lulei/graph2edit-theory1/records/P3_Audit
py=/home/chenrq/miniforge3/envs/gnn270/bin/python3
[[ $# == 1 ]] || refuse_audit 'Use check | pilot | run | resume | verify'
action=$1
case "$action" in check|pilot|run|resume|verify) ;; *) refuse_audit 'Unknown action' ;; esac
[[ $(uname -s) == Linux && $(hostname) == lhu-supgpu02 ]] || refuse_audit 'Authorized Linux server only'
[[ "$PWD" == "$work" && "$(pwd -P)" == "$work" && -x "$py" ]] || refuse_audit 'Check audit directory or interpreter'
[[ ${AUDIT_SCOPE:-} == P2_P3_AUDIT_READONLY && ${AUDIT_JOBS_CHECKED:-} == yes ]] ||
    refuse_audit 'Missing audit authorization or prior-job check'
[[ ${AUDIT_DEADLINE_EPOCH:-} =~ ^[1-9][0-9]{0,10}$ ]] || refuse_audit 'Pass the approved absolute deadline'
for tool in sha256sum taskset flock timeout nvidia-smi; do
    command -v "$tool" >/dev/null || refuse_audit "Missing utility $tool"
done
[[ ! -L .start.lock ]] || refuse_audit 'Indirect lock file'
exec 9>>.start.lock
flock -n 9 || refuse_audit 'Another audit is in progress'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cpu=$("$py" -I -B -S -c 'import os; print(min(os.sched_getaffinity(0)))')
launch="launch_$(date -u +%Y%m%dT%H%M%SZ)_${action}_$$"
mkdir "$launch"
printf 'P3_Audit %s pid=%s log=%s/log\n' "$action" "$$" "$launch"
audit_exit() {
    rc=$?
    trap - EXIT
    printf '%s\nrc=%s\n' "$(date -u +%FT%TZ)" "$rc" > "$launch/exit"
    sha256sum "$launch/log" "$launch/exit" > "$launch/SHA256SUMS"
    printf 'Audit %s rc=%s\n' "$launch" "$rc"
    exit "$rc"
}
trap audit_exit EXIT
run_with_remaining_time() {
    local remaining
    remaining=$(( AUDIT_DEADLINE_EPOCH - $(date +%s) ))
    (( remaining > 0 )) || refuse_audit 'Authorization expired'
    timeout --kill-after=10s "${remaining}s" taskset -c "$cpu" "$py" -I -B -u -X "pycache_prefix=$work/$launch/pycache" "$@"
}
{
    printf 'scope=%s mode=%s deadline=%s host_thread=%s utc=%s\n' "$AUDIT_SCOPE" "$action" "$AUDIT_DEADLINE_EPOCH" "$cpu" "$(date -u +%FT%TZ)"
    sha256sum -c CODE.sha256
    run_with_remaining_time -S audit_entry.py --synthetic
    run_with_remaining_time audit_entry.py "$action"
} > "$launch/log" 2>&1

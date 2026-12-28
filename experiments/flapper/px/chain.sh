#!/usr/bin/env bash
# PX: run cases one after another on one core group.
#   chain.sh <cpus> <n_proc> <wait-for-id or -> <id:timeout_s:mem_gb> ...
# Each case is its own systemd unit (case.py run); this script only waits for rc.pimpleFoam to appear.
set -euo pipefail
PX=/home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px
ROOT=/home/hundo/Projects/Dytiscidae/.cfd/cases/PX
cpus=$1; np=$2; first=$3; shift 3
waitfor() {
    local dir="$ROOT/$1" start=$SECONDS
    while [ ! -s "$dir/rc.pimpleFoam" ]; do
        if (( SECONDS - start >= ${2:-54000} )); then
            echo "$1 missing exit status; inspect saved times and unit before resuming" >&2
            return 1
        fi
        sleep 20
    done
    local rc
    rc=$(cat "$dir/rc.pimpleFoam")
    echo "$(date +%H:%M) $1 exit $rc"
    [ "$rc" = 0 ]
}
[ "$first" != "-" ] && waitfor "$first"
for item in "$@"; do
    IFS=: read -r id to mem <<< "$item"
    if compgen -G "$ROOT/$id/processor*" >/dev/null || compgen -G "$ROOT/$id/log.pimpleFoam*" >/dev/null || [ -e "$ROOT/$id/postProcessing" ]; then
        echo "$id has previous output, inspect before using resume" >&2
        exit 1
    fi
    cd /home/hundo/Projects/Dytiscidae/.cfd && pixi run python $PX/case.py run "$id" "$np" "$to" "$mem" "$cpus" | tail -1
    echo "$(date +%H:%M) $id started on cpus $cpus"
    sleep 30
    waitfor "$id" "$((to + 300))"
done

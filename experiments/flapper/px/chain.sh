#!/usr/bin/env bash
# PX: run cases one after another on one core group.
#   chain.sh <cpus> <n_proc> <wait-for-id or -> <id:timeout_s:mem_gb> ...
# Each case is its own systemd unit (case.py run); this script only waits for rc.pimpleFoam to appear.
set -u
PX=/home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px
ROOT=/home/hundo/Projects/Dytiscidae/.cfd/cases/PX
cpus=$1; np=$2; first=$3; shift 3
waitfor() { while [ ! -f "$ROOT/$1/rc.pimpleFoam" ]; do sleep 20; done; echo "$(date +%H:%M) $1 ended rc $(cat $ROOT/$1/rc.pimpleFoam), $(grep -c '^Time =' $ROOT/$1/log.pimpleFoam) steps, $(grep ClockTime $ROOT/$1/log.pimpleFoam | tail -1)"; }
[ "$first" != "-" ] && waitfor "$first"
for item in "$@"; do
    IFS=: read -r id to mem <<< "$item"
    cd /home/hundo/Projects/Dytiscidae/.cfd && pixi run python $PX/case.py run "$id" "$np" "$to" "$mem" "$cpus" | tail -1
    echo "$(date +%H:%M) $id started on cpus $cpus"
    sleep 30
    waitfor "$id"
done

#!/usr/bin/env bash
set -eu
for dir in "$@"; do
    for pointer in "$dir"/*.latest; do
        [[ -s "$pointer" ]] || continue
        r=$(cat "$pointer")
        echo "=== $r ==="
        for f in jobid launch.log job.log service.log; do
            if [[ -s "$r/$f" ]]; then tail -2 "$r/$f" | cut -c1-220; fi
        done
        if [[ -f "$r/service.log" ]]; then
            awk '/^SM5_RESULT / {n++} /^SM5_TIMEOUT / {t++} /^SM5_ERROR / {e++}
                END {print "results",n+0,"timeouts",t+0,"errors",e+0}' "$r/service.log"
        fi
        if [[ -s "$r/job.log" ]]; then
            grep -E 'step:[0-9]+ - |prefix_sampling submission_step=|Job .* (failed|succeeded|was stopped)' "$r/job.log" | tail -3 | cut -c1-300
        fi
    done
done

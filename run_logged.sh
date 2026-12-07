#!/usr/bin/env bash
# Run any experiment with its full output saved to logs/ and an entry appended to EXPERIMENT_LOG.md.
# Usage: ./run_logged.sh <short-name> <command...>
#   e.g. ./run_logged.sh lattice python -m experiments.lattice_vq
set -uo pipefail
name="$1"; shift
mkdir -p logs
log="logs/$(date +%Y-%m-%d_%H%M)_${name}.log"
start=$(date '+%Y-%m-%d %H:%M')
{ echo "# command: $*"; echo "# started: $start"; echo "# commit: $(git rev-parse --short HEAD 2>/dev/null)"; } > "$log"
PYTHONUNBUFFERED=1 "$@" 2>&1 | grep --line-buffered -v "unauthenticated requests to the HF Hub" | tee -a "$log"
status=${PIPESTATUS[0]}
echo "# finished: $(date '+%Y-%m-%d %H:%M') exit=$status" >> "$log"
printf -- "- %s — \`%s\` — %s — exit %s — log: [%s](%s)\n" "$start" "$name" "$*" "$status" "$log" "$log" >> EXPERIMENT_LOG.md
exit $status

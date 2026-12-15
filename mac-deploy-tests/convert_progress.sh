#!/bin/zsh
# Show task, transfer and disk progress for a given DSV41_MODEL.
set -u
TESTS=${0:A:h}
source "$TESTS/conversion_common.sh" || exit 1
done_n=0
if [ -f "$MODEL/progress.log" ]; then
  done_n=$(wc -w < "$MODEL/progress.log" | tr -d ' ')
fi
last=$(grep -a '^\[convert\] [0-9]*/' "$LOG" 2>/dev/null | tail -n 1)
alive=$(conversion_pid >/dev/null && echo alive || echo STOPPED)
free=$(df -g "$MODEL:h" | awk 'NR==2{print $4}')
echo "$(date '+%H:%M:%S') $alive $MODEL tasks ${done_n}/2748 | disk free $free GiB | ${last:-no transfer logged}"

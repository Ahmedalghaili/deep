#!/bin/bash
# wait for a PID to exit, then run a queue: after_pid.sh <pid> <queue_file>
while kill -0 "$1" 2>/dev/null; do sleep 5; done
exec "$(dirname "$0")/run_queue.sh" "$2"

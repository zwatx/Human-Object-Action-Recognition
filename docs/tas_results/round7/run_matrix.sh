#!/bin/bash
# Round 7 training runs (object-level labels, development folds only). Run from the repository root.
# usage: run_matrix.sh name:heads:seed[:extra args] ...      e.g.  run_matrix.sh "mhdelay8:coarse,fine,op:0:--delay 8"
# The matrix behind the README tables:
#   flat:fine:{0,1,2}                               baseline, one softmax over the object-level classes
#   mh:coarse,fine,op:{0,1,2}                       three label sets side by side
#   mhdelay8:coarse,fine,op:{0,1,2}:--delay 8       targets delayed by 0.5 s      (15, 30, 60: 1, 2, 4 s; 15 with seeds 0-2)
#   mhL5 / mhL7 / mhL9:coarse,fine,op:0:--layers N  shorter history (4, 17, 68 s)
#   mhabs:coarse,fine,op:0:--abs-root               hip position as an extra input
#   mhenrol:coarse,fine,op:{0,1,2}:--enrol          annotated enrolment session
#   mhenroldelay8:coarse,fine,op:0:--enrol --delay 8
#   mhself:coarse,fine,op:0:--enrol --pseudo outputs/tas/r7_mh_s0                              motion only
#   mhtrans:coarse,fine,op:{0,1,2}:--enrol --pseudo outputs/tas/r7_mhdelay15_s0 --pseudo-transcript  motion + step order
# Whole-recording training (the final system) adds "--crop 0 --batch 4" to the same runs, under the names
#   flatfull, mhfull, mhfulldelay8, flatfulldelay8                      seeds 0-2
#   mhfulldelay4 / 15 / 30 / 60, mhfullL3 / L5 / L7 / L9                seeds 0-2  (delay and history curves)
#   mhfullenrol, mhfullenroldelay8, mhfulltrans                         seeds 0-2  (enrolment)
#   mhtally:coarse,fine,op:0:--crop 0 --batch 4 --tally                 executed-step tally as an extra input
# A whole-recording run needs about 3.6 GB of GPU memory.
set -e
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH=src
for spec in "$@"; do
  IFS=: read -r name heads seed extra <<< "$spec"
  out=outputs/tas/r7_${name}_s${seed}
  [ -f "$out/pred_calib.npz" ] && continue
  python scripts/tas_fine.py cv --out "$out" --holdout-calib --heads "$heads" --seed "$seed" $extra
done

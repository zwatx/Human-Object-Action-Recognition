#!/bin/bash
# Decodes every finished run (idempotent): outputs/tas/r7/eval/<name>.json
cd "$(git rev-parse --show-toplevel)"; export PYTHONPATH=src
E=outputs/tas/r7/eval; mkdir -p $E
D="python scripts/tas_fine.py decode --holdout-calib"
ev() { # name variant "seeds" decode-flags...
  local name=$1 v=$2 seeds=$3 runs="" s; shift 3
  [ -f $E/$name.json ] && return
  for s in $seeds; do [ -f outputs/tas/r7_${v}_s$s/pred_calib.npz ] || return; runs="$runs outputs/tas/r7_${v}_s$s"; done
  $D --runs $runs "$@" --tag $name --out $E/$name.json 2>&1 | grep -v Warn > $E/$name.log
}
G="--decoder graph --pows fine=1,op=1 --obs-pow 0.3"
for v in flat flatdelay8 mh mhdelay15 mhabs mhL3 mhL5 mhL7 mhL9 mhdelay4 mhdelay8 mhdelay30 mhdelay60 mhfull mhtally; do
  P=""; [ ${v:0:4} = flat ] && P="--pows fine=1"
  for s in 0 1 2; do ev ${v}_s${s}_argmax $v $s --decoder argmax $P & done
  ev ${v}_e3_argmax $v "0 1 2" --decoder argmax $P &
  wait
done
for v in mhL3 mhL5 mhL7 mhL9 mh mhfull mhtally; do ev ${v}_s0_oracleprim $v 0 --decoder hier --pows fine=1,coarse=1 --oracle coarse & done
for s in 1 2; do ev mh_s${s}_oracleprim mh $s --decoder hier --pows fine=1,coarse=1 --oracle coarse & done
ev mh_e3_oracleprim mh "0 1 2" --decoder hier --pows fine=1,coarse=1 --oracle coarse &
wait
for s in 0 1 2 "0 1 2"; do
  t=s$s; [ "$s" = "0 1 2" ] && t=e3
  ev mh_${t}_cusum mh "$s" --decoder cusum &
  for lag in 0 8 15 30; do ev mh_${t}_graph$lag mh "$s" $G --lag $lag & done
  wait
  for lag in 0 15; do ev mhdelay15_${t}_graph$lag mhdelay15 "$s" $G --lag $lag & done
  ev mhdelay15_${t}_cusum mhdelay15 "$s" --decoder cusum &
  # worker enrolment: same scored recordings with and without the enrolled session
  ev mhenrol_${t}_argmax mhenrol "$s" --decoder argmax --enrol &
  ev mh_${t}_enrolrecs_argmax mh "$s" --decoder argmax --enrol --enrolled-only &
  ev mhself_${t}_argmax mhself "$s" --decoder argmax --enrol --enrolled-only &
  wait
  ev mhenrol_${t}_graph15 mhenrol "$s" $G --lag 15 --enrol &
  ev mh_${t}_enrolrecs_graph15 mh "$s" $G --lag 15 --enrol --enrolled-only &
  ev mhenroldelay15_${t}_argmax mhenroldelay15 "$s" --decoder argmax --enrol &
  ev mhenroldelay15_${t}_graph0 mhenroldelay15 "$s" $G --lag 0 --enrol &
  ev mhenroldelay15_${t}_graph15 mhenroldelay15 "$s" $G --lag 15 --enrol &
  ev mhdelay15_${t}_enrolrecs_argmax mhdelay15 "$s" --decoder argmax --enrol --enrolled-only &
  wait
done
# decision-delay budget: delayed targets, then a decoder
for v in mhdelay8 mhdelay30 mhdelay60; do
  ev ${v}_s0_cusum $v 0 --decoder cusum &
  for lag in 0 8 15; do ev ${v}_s0_graph$lag $v 0 $G --lag $lag & done
  wait
done
for s in 0 1 2; do ev mhtrans_s${s}_argmax mhtrans $s --decoder argmax --enrol --enrolled-only & done
ev mhtrans_s0_graph15 mhtrans 0 $G --lag 15 --enrol --enrolled-only &
ev mhself_s0_graph15 mhself 0 $G --lag 15 --enrol --enrolled-only &
wait
for s in 0 1 2; do
  ev flatdelay8_s${s}_cusum flatdelay8 $s --decoder cusum --pows fine=1 &
  ev mhdelay8_s${s}_enrolrecs_argmax mhdelay8 $s --decoder argmax --enrol --enrolled-only &
  ev mhdelay8_s${s}_cusum mhdelay8 $s --decoder cusum &
  ev mhdelay8_s${s}_graph8 mhdelay8 $s $G --lag 8 &
  ev mhdelay8_s${s}_enrolrecs_graph8 mhdelay8 $s $G --lag 8 --enrol --enrolled-only &
  ev mhenroldelay8_s${s}_graph8 mhenroldelay8 $s $G --lag 8 --enrol &
  ev mhenroldelay8_s${s}_argmax mhenroldelay8 $s --decoder argmax --enrol &
  wait
done
ev mhdelay8_e3_graph8 mhdelay8 "0 1 2" $G --lag 8
# whole-recording training (--crop 0 --batch 4)
OP="--decoder hier --pows fine=1,coarse=1 --oracle coarse"
for v in mhb13 flatfull mhfull mhfulldelay8 mhfullL3 mhfullL5 mhfullL7 mhfullL9 mhfulldelay4 mhfulldelay15 mhfulldelay30 mhfulldelay60; do
  P=""; [ ${v:0:4} = flat ] && P="--pows fine=1"
  for s in 0 1 2; do ev ${v}_s${s}_argmax $v $s --decoder argmax $P & done
  wait
done
for v in mhfullL3 mhfullL5 mhfullL7 mhfullL9; do for s in 0 1 2; do ev ${v}_s${s}_oracleprim $v $s $OP & done; done
for s in 1 2; do ev mhfull_s${s}_oracleprim mhfull $s $OP & done
wait
for s in 0 1 2; do
  ev mhfull_s${s}_cusum mhfull $s --decoder cusum &
  ev mhfull_s${s}_graph0 mhfull $s $G --lag 0 &
  ev mhfull_s${s}_graph8 mhfull $s $G --lag 8 &
  ev mhfull_s${s}_enrolrecs_argmax mhfull $s --decoder argmax --enrol --enrolled-only &
  ev mhfulldelay8_s${s}_cusum mhfulldelay8 $s --decoder cusum &
  ev mhfulldelay8_s${s}_graph8 mhfulldelay8 $s $G --lag 8 &
  wait
  ev mhfulldelay8_s${s}_enrolrecs_graph8 mhfulldelay8 $s $G --lag 8 --enrol --enrolled-only &
  ev mhfullenroldelay8_s${s}_graph8 mhfullenroldelay8 $s $G --lag 8 --enrol &
  ev mhfullenrol_s${s}_argmax mhfullenrol $s --decoder argmax --enrol &
  ev mhfulltrans_s${s}_argmax mhfulltrans $s --decoder argmax --enrol --enrolled-only &
  wait
done
for s in 0 1 2; do ev mhfulldelay15_s${s}_graph15 mhfulldelay15 $s $G --lag 15 & done
ev mhfulldelay8_e3_graph8 mhfulldelay8 "0 1 2" $G --lag 8 &
ev mhfulldelay8_e3_enrolrecs_graph8 mhfulldelay8 "0 1 2" $G --lag 8 --enrol --enrolled-only &
ev mhfullenroldelay8_e3_graph8 mhfullenroldelay8 "0 1 2" $G --lag 8 --enrol &
wait
# is it the three heads, or the operation stream in the filter? flat network and filter without the operation
GF="--decoder graph --pows fine=1 --obs-pow 0.3 --lag 8"
for s in 0 1 2; do
  ev flatfulldelay8_s${s}_argmax flatfulldelay8 $s --decoder argmax --pows fine=1 &
  ev flatfulldelay8_s${s}_graph8 flatfulldelay8 $s $GF &
  ev flatfull_s${s}_graph8 flatfull $s $GF &
  ev flatfull_s${s}_cusum flatfull $s --decoder cusum --pows fine=1 &
  ev mhfulldelay8_s${s}_graph8noop mhfulldelay8 $s $GF &
  # is it the procedure, or the lag? same filter and lag with uniform step transitions (durations kept)
  ev mhfulldelay8_s${s}_graph8noorder mhfulldelay8 $s $G --lag 8 --no-order &
  ev mhfulldelay8_s${s}_graph8free mhfulldelay8 $s $GF --no-order &
  # Table II: procedure trackers with the true primitive of every frame, on top of the network ...
  ev diagW_graph_pose_s$s mhfull $s --decoder graph --oracle coarse --pows fine=1,coarse=1 &
  ev diagW_memory_pose_s$s mhfull $s --decoder memory --oracle coarse --pows fine=1,coarse=1 --leak 0.005 &
  wait
done
wait
# ... and without the pose (only the true primitive stream has a non-zero exponent, so the run does not matter)
ev diagW_graph_labelsonly mhfull 0 --decoder graph --oracle coarse --pows coarse=1
ev diagW_memory_labelsonly mhfull 0 --decoder memory --oracle coarse --pows coarse=1 --leak 0.005
# oracle ladder and the first row of Table II
L=outputs/tas/r7/logs; mkdir -p $L
for s in 0 1 2; do [ -f $L/oracle_diag_mhfull_s$s.txt ] || python docs/tas_results/round7/oracle_diag.py outputs/tas/r7_mhfull_s$s f1,f2,f3,f4,calib > $L/oracle_diag_mhfull_s$s.txt 2>/dev/null & done
[ -f $L/prior_diag.txt ] || python docs/tas_results/round7/prior_diag.py > $L/prior_diag.txt 2>/dev/null &
wait
ls $E/*.json | wc -l

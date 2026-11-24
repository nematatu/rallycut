#!/bin/bash
cd ~/workspace/badminton-match-splitter
for a in "1100 1900" "1900 2700" "2700 3500" "3500 4140"; do
  set -- $a
  .venv/bin/python detect_v9.py testdata/hillerod_v7.mp4 --fps 2 --t0 $1 --t1 $2 --out runs/v9/h2_det_$1.npz >> runs/v9/hillerod_det2.log 2>&1
done
echo ALLDONE >> runs/v9/hillerod_det2.log

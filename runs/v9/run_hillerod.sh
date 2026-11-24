#!/bin/bash
cd ~/workspace/badminton-match-splitter
for a in "0 700" "700 1400" "1400 2100" "2100 2800" "2800 3500" "3500 4140"; do
  set -- $a
  .venv/bin/python detect_v9.py testdata/hillerod_v7.mp4 --fps 3 --t0 $1 --t1 $2 --out runs/v9/hillerod_det_$1.npz >> runs/v9/hillerod_det.log 2>&1
done
echo ALLDONE >> runs/v9/hillerod_det.log

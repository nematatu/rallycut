#!/bin/bash
cd ~/workspace/badminton-match-splitter
for a in "0 300" "300 600" "600 900" "900 1200" "1200 1450"; do
  set -- $a
  .venv/bin/python detect_v9.py testdata/pool_match2.mp4 --fps 4 --t0 $1 --t1 $2 --out runs/v9/pool2_det_$1.npz >> runs/v9/pool2_det.log 2>&1
done
echo ALLDONE >> runs/v9/pool2_det.log

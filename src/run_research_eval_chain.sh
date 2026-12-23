#!/bin/bash
P=/home/emily/miniconda3/envs/mmipVLM/bin/python
cd /home/emily/Wafer_Defect_Project/project/src
{
  echo "=== research eval chain start $(date) ==="
  $P research_eval.py --models stn ms_se ms_nose ms_rot_se hybrid_focal dtp_rot ms_rot_se_focal \
      --sections metrics rotation noise energy uncertainty memory
  echo "=== calibrate dtp $(date) ==="
  $P calibrate_dtp.py --model dtp_rot --budget 0.5
  echo "=== benchmark research models $(date) ==="
  $P benchmark_gpu.py --out-prefix research_ \
      --models stn ms_se ms_nose ms_rot_se hybrid_focal dtp_rot dtp_rot_calibrated ms_rot_se_focal
  echo "=== research eval chain done $(date) ==="
} >> ../results/research_eval.log 2>&1

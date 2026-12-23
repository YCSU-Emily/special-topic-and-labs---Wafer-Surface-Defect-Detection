#!/bin/bash
P=/home/emily/miniconda3/envs/mmipVLM/bin/python
cd /home/emily/Wafer_Defect_Project/project/src
{
  echo "=== research chain start $(date) ==="
  $P train_research.py --which stn ms_se ms_nose ms_rot_se hybrid_focal dtp_rot ms_rot_se_focal --epochs 20
  echo "=== research chain done $(date) ==="
} >> ../results/training_research.log 2>&1

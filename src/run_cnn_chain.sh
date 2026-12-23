#!/bin/bash
P=/home/emily/miniconda3/envs/mmipVLM/bin/python
cd /home/emily/Wafer_Defect_Project/project/src
{
  echo "=== chain start $(date) ==="
  $P train_channel_reduction.py --epochs 20 --variants opt_b opt_c
  $P train_rotation.py --epochs 20
  echo "=== chain done $(date) ==="
} >> ../results/training.log 2>&1

#!/bin/bash
P=/home/emily/miniconda3/envs/mmipVLM/bin/python
cd /home/emily/Wafer_Defect_Project/project/phase2/src
{
 echo "=== seed chain start $(date) ==="
 $P train_seeds.py --seeds 43 44 45 46
 echo "=== seed chain done $(date) ==="
} >> ../results/training_seeds.log 2>&1

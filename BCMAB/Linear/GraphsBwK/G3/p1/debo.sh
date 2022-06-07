#!/bin/bash
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=4-00:00:00
#SBATCH --job-name=debog3p1
#SBATCH -o debo.log

source ~/.bashrc
conda activate debo

time python -u UCB_wrt_B.py

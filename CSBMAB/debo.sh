#!/bin/bash
#SBATCH -c 13
#SBATCH --gres=gpu:1
#SBATCH --time=4-00:00:00
#SBATCH --job-name=debog5N
#SBATCH -o debo.log

source ~/.bashrc
conda activate debo

time python -u Offline_N.py

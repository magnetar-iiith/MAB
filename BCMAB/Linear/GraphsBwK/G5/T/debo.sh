#!/bin/bash
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH --time=4-00:00:00
#SBATCH --job-name=debog5T
#SBATCH -o debo.log

source ~/.bashrc
conda activate debo

time python -u Offline_T.py

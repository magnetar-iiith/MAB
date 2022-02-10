#!/bin/bash
#SBATCH -c 20
#SBATCH -p long
#SBATCH --mem-per-cpu=2G
#SBATCH --time=3-00:00:00
#SBATCH --mail-type=ALL

# python3 -m ensurepip --default-pip --user
# python3 -m pip install pipreqs
# pipreqs /home/iiit/sambhav.solanki/DP-MAB/
# python3 -m pip install -r /home/iiit/sambhav.solanki/DP-MAB/requirements.txt
for i in {1..10}
do
    folderName="/home/iiit/sambhav.solanki/data/data_${i}"
    # mkdir $folderName
    # python3 /home/iiit/sambhav.solanki/DP-MAB/generator.py
    # cp '/home/iiit/sambhav.solanki/DP-MAB/producers.txt' ${folderName}/producers.txt
    # echo "Producer Created"
    outname="g_2"
    stp=0.2
    sync=3
    echo "Starting run: data ${i} , sync ${outname}"
    prd="${folderName}/producers.txt"
    out="${folderName}/${outname}" 
    time python3 /home/iiit/sambhav.solanki/DP-MAB/main.py ${sync} ${out} ${stp} ${prd}
done

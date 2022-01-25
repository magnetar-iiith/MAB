#!/usr/bin/env bash

sync=(0 1 3 3 3)
outname=(unsync perfect g_noisy_10 g_noisy_2 g_noisy_4)
stp=(1 1 1 0.2 0.4)

for i in {1..20}
do
    folderName="/home/mll/plots2/data_${i}"
    # echo ${folderName}
    python generator.py
    mkdir $folderName
    cp './producers.txt' ${folderName}/producers.txt
    for j in {0..4}
    do
        
	out="/home/mll/plots2/data_${i}/${outname[${j}]}"
	# echo ${out}
	time python main.py ${sync[${j}]} ${out} ${stp[${j}]} &
    done
    wait
    echo $i completed
done

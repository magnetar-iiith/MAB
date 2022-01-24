#!/usr/bin/env bash

sync=(0 1 3 3 3 3)
outname=(unsync perfect g_noisy_10 g_noisy_2 g_noisy_4 g_noisy_6)
stp=(1 1 1 0.2 0.4 0.6)

for i in {1..20}
do
    folderName = '~/plots2/data_${i}'
    python generator.py
    mkdir ${folderName}
    cp './producers.txt' '${folderName}/producers.txt'
    for j in {0..5}
    do
        python main.py ${sync[${j}]} ${outname[${j}]} ${stp[${j}]}
    done
done
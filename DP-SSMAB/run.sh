#!/usr/bin/env bash

# sync=(0 1 4 3 3)
# outname=(unsync thold perfect g_skip_2 g_skip_4)
# stp=(1 1 1 0.2 0.4)
sync=(3 3)
outname=(g_skip_budget_2 g_budget_4)
stp=(0.2 0.4)
# for i in {0..4}
# do
#     out="/home/mll/plots2/debug/${outname[${i}]}"
#     echo "Starting job: ${i}"
#     time python main.py ${sync[${j}]} ${out} ${stp[${j}]} &
# done
# wait
# echo "All Jobs Completed"
for i in {21..21}
do
    folderName="/home/mll/plots2/data_${i}"
    mkdir $folderName
    echo ${folderName}
    python generator.py
    cp '/home/mll/DP-SSMAB/MAB/DP-SSMAB/producers.txt' ${folderName}/producers.txt
    for j in {0..0}
    do
    	prd="/home/mll/plots2/data_${i}/producers.txt" 
        out="/home/mll/plots2/data_${i}/${outname[${j}]}"
	    # echo ${out}
	    time python main.py ${sync[${j}]} ${out} ${stp[${j}]} ${prd}&
    done
    wait
    echo $i completed
done

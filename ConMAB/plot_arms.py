import numpy as np 

import matplotlib.pyplot as plt
import json
import matplotlib.patches as mpatches
import matplotlib
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes
#matplotlib.rc('xtick', labelsize=11.5) 
#matplotlib.rc('ytick', labelsize=11.5)
matplotlib.rcParams.update({'figure.autolayout': True})
plt.tick_params(axis='both', which='major', labelsize=15)
out_fil = "final_dpi_300_bs_2.png"
N= 40

'''
gatti_4 = "out_gatti_S_1_n_4.txt"
gatti_7 = "out_gatti_S_1_n_7.txt"
reg_gatti= []
index_gatti = [4, 7]
'''
###################################
mlinucb_1 = "T_10K_bs_1.txt"
mlinucb_5 = "T_10K_bs_5.txt"
mlinucb_10 = "T_10K_bs_10.txt"
mlinucb_25 = "T_10K_bs_25.txt"
mlinucb_50 = "T_10K_bs_50.txt"
mlinucb_75 = "T_10K_bs_75.txt"
mlinucb_100 = "T_10K_bs_100.txt"
mlinucb_125 = "T_10K_bs_125.txt"
mlinucb_150 = "T_10K_bs_150.txt"


reg_linucb_T_10K = []
reg_linucb_T_100K = []
reg_linucb_T_1000K = []
index_linucb = [1, 5, 10, 25, 50, 75, 100, 125, 150]
index_tick = [1, 10, 25, 50, 75, 100, 125, 150]
index_linucb_1 = [50, 75, 100, 125, 150]
####################################
fi_name_10k = "T_10K_bs_"
end = ".txt"
for bs in index_linucb:
	file_name = fi_name_10k + str(bs) + end
	with open(file_name, 'r') as infile:
		temp = json.load(infile)
	in1 = []
	for k, v in temp.items():
		in1.append(v)
	in1 = np.array(in1)/N
	in1 = np.cumsum(in1)
	reg_linucb_T_10K.append(in1[-1])
#####################################

####################################
fi_name_100k = "T_100K_bs_"
end = ".txt"
for bs in index_linucb:
	file_name = fi_name_100k + str(bs) + end
	with open(file_name, 'r') as infile:
		temp = json.load(infile)
	in1 = []
	for k, v in temp.items():
		in1.append(v)
	in1 = np.array(in1)/N
	in1 = np.cumsum(in1)
	reg_linucb_T_100K.append(in1[-1])
#####################################

####################################
fi_name_1000k = "T_1000K_bs_"
end = ".txt"
for bs in index_linucb:
	file_name = fi_name_1000k + str(bs) + end
	with open(file_name, 'r') as infile:
		temp = json.load(infile)
	in1 = []
	for k, v in temp.items():
		in1.append(v)
	in1 = np.array(in1)/N
	in1 = np.cumsum(in1)
	reg_linucb_T_1000K.append(in1[-1])
#####################################

col = ['r', 'b', 'g']

'''
red_patch  = mpatches.Patch(color='red', label = 'T=10k', linestyle= '-')
blue_patch = mpatches.Patch(color='blue', label='T=100k', linestyle= '-')
green_patch  = mpatches.Patch(color='green', label = 'T=1000k', linestyle= '-')
'''
fig, ax = plt.subplots()
#ax.legend(handles = [red_patch, blue_patch, green_patch],  prop={'size': 10})

ax.set_ylabel('Regret')
ax.set_xlabel('Batch Size(bs)')

#plt.plot(index_gatti, reg_gatti, linestyle='--', marker='o' ,color=col[0], linewidth = 2)
ax.plot(index_linucb, reg_linucb_T_10K, linestyle= '-', marker='^', color=col[0], linewidth = 2, label="T=10k")
ax.plot(index_linucb, reg_linucb_T_100K, linestyle= '--', marker='v', color=col[1], linewidth = 2, label="T=100k")
ax.plot(index_linucb, reg_linucb_T_1000K, linestyle= '-.', marker='x', color=col[2], linewidth = 2, label="T=1000k", markersize=7)
ax.set_xticks(index_tick)
axins = zoomed_inset_axes(ax, 2, loc=7) # zoom-factor: 2.5, location: center left
axins.plot(index_linucb, reg_linucb_T_10K, linestyle= '-', marker='^', color=col[0], linewidth = 2)
axins.plot(index_linucb, reg_linucb_T_100K, linestyle= '--', marker='v', color=col[1], linewidth = 2)
axins.plot(index_linucb, reg_linucb_T_1000K, linestyle= '-.', marker='x', color=col[2], linewidth = 2,  markersize=7)
axins.set_xticks(index_tick)
x1, x2, y1, y2 = 70, 130, 0, 7500 # specify the limits
axins.set_xlim(x1, x2) # apply the x-limits
axins.set_ylim(y1, y2) # apply the y-limits
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
mark_inset(ax, axins, loc1=1, loc2=2, fc="none", ec="0.5")
plt.rc('legend', fontsize=12)
ax.legend()
plt.savefig(out_fil, dpi=300)
#plt.show()

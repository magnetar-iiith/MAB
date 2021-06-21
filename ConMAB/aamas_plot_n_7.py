import numpy as np
import matplotlib.pyplot as plt
import json
import matplotlib.patches as mpatches
import matplotlib
#matplotlib.rc('xtick', labelsize=11.5)
#matplotlib.rc('ytick', labelsize=11.5)
matplotlib.rcParams.update({'figure.autolayout': True})
plt.tick_params(axis='both', which='major', labelsize=15)
out_fil = "final_n_7_N40_10_6_8.png"
N= 40


gatti_7      = "gatti_n7_10_6_40_1.txt"
mlinucb_7    = "output_FINAL_expost_v2_1.txt"
msuplinucb_7 = "out_eff_suplinucb_n7_10_6_40_1.txt"
ind = [1, 200000, 400000, 600000, 800000, 1000000]
###################################
'''
mlinucb_4 = "output_FINAL_expost_v2_n_4.txt"
mlinucb_7 = "output_FINAL_expost_v2_n_7.txt"
mlinucb_12 = "output_FINAL_expost_v2_n_12.txt"
mlinucb_20 = "output_FINAL_expost_v2_n_20.txt"
mlinucb_30 = "output_FINAL_expost_v2_n_30.txt"
'''
####################################
with open(gatti_7, 'r') as infile:
	temp = json.load(infile)

in1 = []
for k, v in temp.items():
	in1.append(v)
in1 = np.array(in1)/N
in1 = np.cumsum(in1)
gatti_reg = []
mlinucb_reg = []
suplinucb_reg =[]
####################################
with open(mlinucb_7, 'r') as infile:
	temp = json.load(infile)

in2 = []
for k, v in temp.items():
	in2.append(v)
in2 = np.array(in2)/N
in2 = np.cumsum(in2)
####################################

####################################
with open(msuplinucb_7, 'r') as infile:
	temp = json.load(infile)

in3 = []
for k, v in temp.items():
	in3.append(v)
in3 = np.array(in3)/N
in3 = np.cumsum(in3)
####################################
for k in ind:
	j = k-1
	gatti_reg.append(in1[j])
	mlinucb_reg.append(in2[j])
	suplinucb_reg.append(in3[j])

col = ['r', 'b', 'g']
print(mlinucb_reg[5], suplinucb_reg[5])

red_patch  = mpatches.Patch(color='red', label = 'M-Reg')
blue_patch = mpatches.Patch(color='blue', label='M-ELinUCB-S')
green_patch = mpatches.Patch(color='green', label='M-SupLinUCB-S')
plt.legend(handles = [red_patch, blue_patch, green_patch])

plt.ylabel('Regret')
plt.xlabel('Rounds(T)')
'''
plt.plot(ind, gatti_reg, linestyle= '--', marker='o', color=col[0], linewidth = 2, label = 'M-Reg')
plt.plot(ind, mlinucb_reg, linestyle= '-', marker='^', color=col[1], linewidth = 2, label='M-ELinUCB-S')
plt.plot(ind, suplinucb_reg, linestyle= '-.', marker='v', color=col[2], linewidth = 2, label='M-SupLinUCB-S')
'''
#line1, = plt.plot(ind, gatti_reg, linestyle= '--', marker='^', color=col[0], linewidth = 2, label = 'M-Reg')
line2, = plt.plot(ind, mlinucb_reg, linestyle= '-', marker='o', color=col[1], linewidth = 2, label='M-ELinUCB-S')
line3, = plt.plot(ind, suplinucb_reg, linestyle= '-.', marker='v', color=col[2], linewidth = 2, label='M-SupLinUCB-S')
plt.legend(handles=[line2, line3])
plt.savefig(out_fil, dpi=300)

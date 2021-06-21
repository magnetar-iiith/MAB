import numpy as np 
import matplotlib.pyplot as plt
import json
import matplotlib.patches as mpatches
import matplotlib
#matplotlib.rc('xtick', labelsize=11.5) 
#matplotlib.rc('ytick', labelsize=11.5)
matplotlib.rcParams.update({'figure.autolayout': True})
plt.tick_params(axis='both', which='major', labelsize=15)
out_fil = "final_n_7.png"
N= 40

gatti_4 = "out_gatti_S_1_n_4.txt"
gatti_7 = "out_gatti_S_1_n_7.txt"
###################################
mlinucb_4 = "output_FINAL_expost_v2_n_4.txt"
mlinucb_7 = "output_FINAL_expost_v2_n_7.txt"
mlinucb_12 = "output_FINAL_expost_v2_n_12.txt"
mlinucb_20 = "output_FINAL_expost_v2_n_20.txt"
mlinucb_30 = "output_FINAL_expost_v2_n_30.txt"

####################################
with open(gatti_7, 'r') as infile:
	temp = json.load(infile)

in1 = []
for k, v in temp.items():
	in1.append(v)
in1 = np.array(in1)/N
in1 = np.cumsum(in1)
####################################
with open(mlinucb_7, 'r') as infile:
	temp = json.load(infile)

in2 = []
for k, v in temp.items():
	in2.append(v)
in2 = np.array(in2)/N
in2 = np.cumsum(in2)
####################################

col = ['r', 'b']

blue_patch = mpatches.Patch(color='blue', label='M-LinUCB-S')
red_patch  = mpatches.Patch(color='red', label = 'M-Reg')

plt.legend(handles = [blue_patch, red_patch])
plt.ylabel('Regret')
plt.xlabel('Rounds(T)')

plt.plot(list(range(len(in1))), in1, col[0])
plt.plot(list(range(len(in2))), in2, col[1])

plt.savefig(out_fil)

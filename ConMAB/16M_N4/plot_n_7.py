import numpy as np
import matplotlib.pyplot as plt
import json
import matplotlib.patches as mpatches
import matplotlib
#matplotlib.rc('xtick', labelsize=11.5)
#matplotlib.rc('ytick', labelsize=11.5)
matplotlib.rcParams.update({'figure.autolayout': True})
plt.tick_params(axis='both', which='major', labelsize=15)
out_fil = "final_n_7_16M_4.png"
N= 4

batch_final = "batch_linucb_s_16M_4.txt"
suplinucb_s = "suplinucb_s_expost_16M_4.txt"
chuetal     = "chuetal_non_expost_16M_4.txt"
####################################
with open(batch_final, 'r') as infile:
	temp = json.load(infile)

in1 = []
for k, v in temp.items():
	in1.append(v)
in1 = np.array(in1)/N
in1 = np.cumsum(in1)
####################################
with open(suplinucb_s, 'r') as infile:
	temp = json.load(infile)

in2 = []
#print (type(in2))
for k, v in temp.items():
	#print (type(in2))
	in2.append(v)
in2 = np.array(in2)/N
in2 = np.cumsum(in2)
####################################
with open(chuetal, 'r') as infile:
	temp = json.load(infile)

in3 = []
for k, v in temp.items():
	in3.append(v)
in3 = np.array(in3)/N
in3 = np.cumsum(in3)



col = ['r', 'b', 'k']

red_patch  = mpatches.Patch(color='red', label = 'M-LinUCB-S')
blue_patch = mpatches.Patch(color='blue', label='M-SupLinUCB-S')
black_patch = mpatches.Patch(color='black', label='SupLinUCB-Chuetal')
plt.legend(handles = [red_patch, blue_patch, black_patch])
plt.ylabel('Regret')
plt.xlabel('Rounds(T)')

plt.plot(list(range(len(in1))), in1, col[0])
plt.plot(list(range(len(in2))), in2, col[1])
plt.plot(list(range(len(in3))), in3, col[2])
plt.savefig(out_fil)

import numpy as np
import random
import math
from scipy.stats import bernoulli
import matplotlib.pyplot as plt
from math import e
'''
from linucb_v1 import linucb_v1
from linucb_v2 import linucb_v2
from exp3_v2 import exp3_v2
from exp3_v3 import exp3_v3
from loss_exp3_v2 import loss_exp3_v2
from loss_exp3_v1 import loss_exp3_v1
'''
import sys
import json
#dimension of context
d = 4
#number of different values in one dimension
num_val =4
n = int(input("Number of arms(n): "))
N = int(input("Number of iterations(N): "))
T = int(input("Number of rounds(T): "))

context = {}
for num in range(n):
	c1 = random.sample(range(1,30), num_val)
	c2 = random.sample(range(1,30), num_val)
	c3 = random.sample(range(1,30), num_val)
	c4 = random.sample(range(1,30), num_val)
#c5 = random.sample(range(1,10), num_val)

	temp_context = {}
	count = 0
	for i in c1:
		for j in c2:
			for k in c3:
				for l in c4:
					#for m in c5:
					#normalize = i+j+k+l

					t = np.array([i,j,k,l])
					temp_norm = np.linalg.norm(t)
					t = t/ temp_norm
					temp_context[count] = t.tolist()
					count += 1
	context[num] = temp_context

context_file = 'chuetal_context.txt'
#writing the context dictionary in file
with open(context_file, 'w') as outfile:
	json.dump(context, outfile)

###############################################
#number of arms

bid_arr = np.random.uniform([0.1]*n, [0.9]*n)
#bid_arr = [1]*n
#keeping bid of the array same for all rounds
bid_file = 'chuetal_bids.txt'
with open(bid_file,'w') as outfile:
	for item in bid_arr:
		outfile.write('%f\n' % item)

##############################################
#context arrival matrix formation
mat = {}
#number of iterations

num_context = num_val**d
for i in range(N):
	vec = []
	for j in range(T):
		temp1 = np.random.randint(0, num_context -1, size=n)
		vec.append(temp1.tolist())
	mat[i] = vec

con_ind_file = "chuetal_context_mat.txt"
with open(con_ind_file, 'w') as outfile:
	json.dump(mat, outfile)

##############################################
#actual theta values of arms
act_the = {}

temp = np.random.uniform([0.1]*d, [0.9]*d)
#sum_temp = np.sum(temp)
temp_norm = np.linalg.norm(temp)
temp /= temp_norm
act_the[0] = temp.tolist()


theta_file = "chuetal_theta.txt"
with open(theta_file, 'w') as outfile:
	json.dump(act_the, outfile)
'''
##############################################
#calculating actual mu's for each context and arm
act_mu = {}
for k in range(n):
	temp = []
	temp_the = act_the[k]
	for i, j in context.items():
		t = np.dot(temp_the, j)
		temp.append(t)
	act_mu[k] = temp

str_n = "click_"
end_n  = ".txt"


##############################################
#calculating clicks for each arm and each iterations and storing in files

act_click = {}
for k in range(n):
	t1 = []
	act_click = {}
	for i in range(N):
		con_seq = mat[i]
		temp_arr = act_mu[k]
		t = []
		for j in range(T):
			con_ind = con_seq[j]
			mu_val = temp_arr[con_ind]
			click  = bernoulli.rvs(mu_val)
			t.append(click)

		t1.append(t)
	act_click[k] = t1
	fil_n = str_n + str(k) + end_n
	with open(fil_n, 'w') as outfile:
		json.dump(act_click, outfile)
'''

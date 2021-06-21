#Implementation of chu et al algorithm in their setting
#Common theta for all but different contexts and no round robin order

import numpy as np
import random
import math
from scipy.stats import bernoulli
import matplotlib.pyplot as plt
from math import e
import sys
import json
import time
start_time = time.time()
#first argument-> number of arms
#second argument -> number of iterations(N)
#third argument -> number of rounds(T)
n = int(sys.argv[1])
N = int(sys.argv[2])
T = int(sys.argv[3])
i = 0
d = 4 #dimension of the context
bids = {}
bid  = []
with open('chuetal_bids.txt', 'r') as infile:
	for line in infile:
		#print(float(line))
		if i < n :
			bids[i] = float(line)
			bid.append(float(line))
			i += 1

################################
#act_the = {}
with open('chuetal_theta.txt', 'r') as infile:
	act_the_1 = json.load(infile)
i = 0
act_the = act_the_1["0"] #one vector

#act_the = {int(k):v for k, v in act_the.items()}
#print(type(data))
#print(act_the)
################################
with open('chuetal_context.txt', 'r') as infile:
	contexts = json.load(infile)
contexts = {int(k):v for k, v in contexts.items()}
################################
with open('chuetal_context_mat.txt', 'r') as infile:
	ind_cont = json.load(infile)
ind_cont = {int(k):v for k, v in ind_cont.items()}
'''
################################
#taking the click inputs for each arm from the files
click_dat = {}
str_n = "click_"
end_n  = ".txt"
for k in range(n):
	fil_n = str_n + str(k) + end_n
	with open(fil_n, 'r') as infile:
		temp = json.load(infile)
		#print (type(temp))
	click_dat[k] = temp[str(k)]
'''
################################
#Algorithm
#Initialize
alpha   = 1
regret  = {}
A       = {}
c       = {}
est_the = {}

def initiate(n, T):
	A = {}
	c = {}
	for j in range(int(np.log(T))):
		A[j] = np.identity(d)
		c[j] = np.zeros(d)
	return (A, c)

def baselinucb(alpha, A, c, s, x_t, avail_agents):
	A_inv = np.linalg.inv(A[s])
	temp_c = c[s]
	theta = np.matmul(A_inv, temp_c)
	width ={}
	estimate ={}
	for i in avail_agents:
		width[i] = alpha*(math.sqrt(np.matmul(np.matmul(A_inv, x_t[i]), x_t[i])))
		estimate[i] = np.dot(theta, x_t[i])
	return (width, estimate)

act_mu  ={}
act_val ={}
#calculating actual mu for each context
for j in range(n):
	temp  = []
	temp2 = []
	cont_arr = contexts[j]
	for i in range(len(cont_arr)):
		temp_cont = cont_arr[str(i)]

		temp1 = np.dot(act_the, temp_cont)
		temp.append(temp1)
		temp2.append(temp1*bids[j])
	act_mu[j] = temp
	act_val[j] = temp2
#####################################
for i in range(T):
	regret[i] = 0

def update_A_c(A, c, s, I_t, x_t, r_t,d):
	res = np.reshape(x_t, (1, d))
	res1 = np.reshape(x_t, (d, 1))
	A[s] += np.matmul(res1, res)
	c[s] += r_t * np.array(x_t)
	return (A, c)

for i in range(N):
	A, c = initiate(n, T)
	ctx_arr = ind_cont[i]
	print(i)
	print("--- %s seconds ---" % (time.time() - start_time))
	counter = 1
	counter1 = 1
	counter2 = 1
	counter3 = 1
	start_time = time.time()

	for j in range(T):
		ind_arr = ctx_arr[j]
		x_t = {}
		true_value = []
		true_mu     = []
		for num in range(n):
			context_num = ind_arr[num]
			x_t[num] = contexts[num][str(context_num)]
			true_value.append(act_val[num][context_num])
			true_mu.append(act_mu[num][context_num])
		#x_t = np.array(contexts[ind])
		#print(x_t)
		s   = 1								#variable for filtering
		avail_agents = [k for k in range(n)] #initializing available agents for each round to all agents
		#true_value = act_val[ind] #act_val is multiplication of actual mu and bids
		I_star = np.argmax(true_value)

		#generate actual click
		rew = bernoulli.rvs(true_mu)
		designated_agent = (j%n)   #turn of the agent based on round robin order
		#print (designated_agent)
		flag_selected = False
		flag_decision_block = -1  #to check in which if condition it the algorithm will be updated
		########################################################################
		#algorithm
		while(flag_selected==False):
			width, estimate = baselinucb(alpha, A, c, s, x_t, avail_agents) #make changes in the function
			#print(avail_agents, j)
			fl1 = -1
			fl2 = -1
			fl3 = -1
			flag_decision_block = -1
			for k in avail_agents:
				#res = np.reshape(x_t, (1, d))
				#res1 = np.reshape(x_t, (d, 1))
				if width[k] > 1/(math.sqrt(T)):
					fl1 =0
				if width[k] > 2**(-1*s):
					fl2 = 0
					select_agent = k
					break
			if fl2==0:
				flag_decision_block = 1
			elif fl1 == -1:
				flag_decision_block = 2
			elif fl2 == -1:
				flag_decision_block = 3

			if (flag_decision_block==1):
				counter +=1
				I_t = designated_agent
				r_t = rew[I_t]
				flag_selected = True
				A, c = update_A_c(A, c, s, I_t, x_t[I_t], r_t,d)
			elif (flag_decision_block==2):
				counter1+=1
				compare_dict = {}
				for k in avail_agents:
					compare_dict[k] = bids[k]*(width[k]+ estimate[k])
				I_t = max(compare_dict, key= compare_dict.get)
				flag_selected = True
			elif (flag_decision_block==3):
				counter2+=1
				temp_arr = []
				temp_est_arr = []
				for k in avail_agents:
					temp_est_arr.append(width[k]+ estimate[k])
				max_val = max(temp_est_arr) - (2**(1-s))
				for k in avail_agents:
					if (width[k]+ estimate[k]) >= max_val:
						temp_arr.append(k)
				avail_agents = temp_arr
				s += 1
			else:
				I_t = designated_agent    ###different from current algorithm Line 17
				counter3 +=1
				'''
				temp_dict = {}
				for k in avail_agents:
					temp_dict = bids[k]*(estimate[k])
				I_t = max(temp_dict, key= temp_dict.get)
				'''
				flag_selected =True


		print (j, counter, counter1, counter2, counter3)
		########################################################################
		#click_sel[j] = rew[I_t]
		regret[j] += true_value[I_star] - true_value[I_t]
		#print (counter, j)

out = "out_eff_original_setting_1.txt"
with open(out, 'w') as outfile:
	json.dump(regret, outfile)

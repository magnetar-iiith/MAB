#tried it to make it efficient by not calculating the estimate when width is less than 2^-s with vector [1,1..] which didnt worked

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
with open('bids.txt', 'r') as infile:
	for line in infile:
		#print(float(line))
		if i < n :
			bids[i] = float(line)
			bid.append(float(line))
			i += 1

################################
#act_the = {}
with open('theta.txt', 'r') as infile:
	act_the_1 = json.load(infile)
i = 0
act_the = {}
for k, v in act_the_1.items():
	if i < n:
		act_the[int(k)] = v
		i += 1
#act_the = {int(k):v for k, v in act_the.items()}
#print(type(data))
#print(act_the)
################################
with open('context.txt', 'r') as infile:
	contexts = json.load(infile)
contexts = {int(k):v for k, v in contexts.items()}
################################
with open('context_mat.txt', 'r') as infile:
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
	psi = {}
	for i in range(n):
		temp = {}
		for j in range(int(np.log(T))):
			temp[j+1] = []
		psi[i] = temp
	return (psi)

store_A = {}
store_c	  	= {}
for i in range(n):
	temp = {}
	for j in range(int(np.log(T))):
		temp[j+1] = -1
	store_A[i] = temp
	store_c		   = temp

def baselinucb(alpha, psi, s, contexts, ctx_arr, click_sel, x_t, avail_agents, d):
	global store_c
	global store_A
	A_inv = {}
	c = {}
	theta = {}
	width ={}
	estimate ={}
	for i in avail_agents:
		temp  = np.identity(d)
		temp1 = np.zeros(d)
		filter_arr = psi[i][s]
		if store_A[i][s] != -1:
			temp  = store_A[i][s]
			temp1 = store_c[i][s]
		else:
			if len(filter_arr)!=0:
				for j in filter_arr:
					cont_num = ctx_arr[j]
					cont     = np.array(contexts[cont_num])
					res = np.reshape(cont, (1, d))
					res1 = np.reshape(cont, (d, 1))
					temp += np.matmul(res1, res)
					temp1+= click_sel[j] * cont
		A_inv[i] = 	np.linalg.inv(temp)
		c[i]     = temp1
		theta[i] = np.matmul(A_inv[i], c[i])
		width[i] = alpha*(math.sqrt(np.matmul(np.matmul(A_inv[i], x_t), x_t)))
		estimate[i] = np.dot(theta[i], x_t)
		temp_x= np.ones(d)
		temp_width = alpha*(math.sqrt(np.matmul(np.matmul(A_inv[i], temp_x), temp_x)))
		if temp_width < 2**(-1*s):
			store_A[i][s] = temp
			store_c[i][s] = c[i]
	return (width, estimate)

act_mu  ={}
act_val ={}
#calculating actual mu for each context
for i in range(len(contexts)):
	temp  = []
	temp2 = []
	for j in range(n):
		temp1 = np.dot(act_the[j], contexts[i])
		temp.append(temp1)
		temp2.append(temp1*bids[j])
	act_mu[i] = temp
	act_val[i] = temp2
#####################################
for i in range(T):
	regret[i] = 0

for i in range(N):
	psi = initiate(n, T)
	click_sel = [-1 for k in range(T)]   #initializing the click got from I_t to calculate the estimates
	ctx_arr = ind_cont[i]
	print(i)
	print("--- %s seconds ---" % (time.time() - start_time))
	counter = 1
	counter1 = 1
	counter2 = 1
	counter3 = 1
	start_time = time.time()

	for j in range(T):
		ind = ctx_arr[j]
		x_t = np.array(contexts[ind])
		#print(x_t)
		s   = 1								#variable for filtering
		avail_agents = [k for k in range(n)] #initializing available agents for each round to all agents
		true_value = act_val[ind] #act_val is multiplication of actual mu and bids
		I_star = np.argmax(true_value)

		#generate actual click
		rew = bernoulli.rvs(act_mu[ind])
		designated_agent = (j%n)   #turn of the agent based on round robin order
		#print (designated_agent)
		flag_selected = False
		flag_decision_block = -1  #to check in which if condition it the algorithm will be updated
		########################################################################
		#algorithm
		while(flag_selected==False):
			width, estimate = baselinucb(alpha, psi, s, contexts, ctx_arr, click_sel, x_t, avail_agents, d)
			#print(avail_agents, j)
			fl1 = -1
			fl2 = -1
			flag_decision_block = -1
			for k in avail_agents:
				#res = np.reshape(x_t, (1, d))
				#res1 = np.reshape(x_t, (d, 1))
				if width[k] > 1/(math.sqrt(T)):
					fl1 =0
				if width[k] > 2**(-1*s):
					fl2 = 0
			if fl1 == -1:
				flag_decision_block = 2
			elif fl2 == -1:
				flag_decision_block = 3

			if (designated_agent in avail_agents) and (width[designated_agent] > 2**(-1*s)):
				counter +=1
				I_t = designated_agent
				flag_selected = True
				psi[I_t][s].append(j)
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
		click_sel[j] = rew[I_t]
		regret[j] += true_value[I_star] - true_value[I_t]
		#print (counter, j)
print(time.time()- start_time)
out = "out_baselinucb_eff_same_1.txt"
with open(out, 'w') as outfile:
	json.dump(regret, outfile)

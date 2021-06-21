#In this we will store A and c values for each agent and each 's'.
#To update the A and c value will introduce the a new function which will take I_t, x_t, s , A and c as input and return the updated A and c values
# Need to rewrite the baselinucb to use the above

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
	A = {}
	c = {}
	for i in range(n):
		temp  = {}
		temp1 = {}
		for j in range(int(np.log(T))):
			temp[j+1]  = np.identity(d)
			temp1[j+1] = np.zeros(d)
		A[i] = temp
		c[i] = temp1
	return (A, c)

def baselinucb(alpha, A, c, s, x_t, avail_agents):
	A_inv = {}
	temp_c = {}
	theta = {}
	width ={}
	estimate ={}
	for i in avail_agents:
		A_inv[i]  = np.linalg.inv(A[i][s])
		temp_c[i] = c[i][s]
		theta[i] = np.matmul(A_inv[i], temp_c[i])
		width[i] = alpha*(math.sqrt(np.matmul(np.matmul(A_inv[i], x_t), x_t)))
		estimate[i] = np.dot(theta[i], x_t)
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


def update_A_c(A, c, s, I_t, x_t, r_t,d):
	res = np.reshape(x_t, (1, d))
	res1 = np.reshape(x_t, (d, 1))
	A[I_t][s] += np.matmul(res1, res)
	c[I_t][s] += r_t * x_t
	return (A, c)
dict_s = {}
for i in range(N):
	A, c = initiate(n, T)
	click_sel = [-1 for k in range(T)]   #initializing the click got from I_t to calculate the estimates
	ctx_arr = ind_cont[i]
	print(i)
	print("--- %s seconds ---" % (time.time() - start_time))
	counter = 1
	counter1 = 1
	counter2 = 1
	counter3 = 1
	start_time = time.time()
	s_counter = [0 for k in range(int(np.log(T))+1)]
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
			width, estimate = baselinucb(alpha, A, c, s, x_t, avail_agents)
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
				r_t = rew[I_t]
				flag_selected = True
				A, c = update_A_c(A, c, s, I_t, x_t, r_t,d)
				#psi[I_t][s].append(j)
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
				#I_t = designated_agent    ###different from current algorithm Line 17


				temp_dict = {}
				for k in avail_agents:
					temp_dict[k] = bids[k]*(estimate[k])
				#print(temp_dict)
				I_t = max(temp_dict, key= temp_dict.get)

				counter3 +=1
				flag_selected =True

		#print (counter, counter1, counter2, counter3)
		########################################################################
		click_sel[j] = rew[I_t]
		regret[j] += true_value[I_star] - true_value[I_t]
		s_counter[s] += 1
		#print (counter, j)
	dict_s[i] = s_counter

print("--- %s seconds ---" % (time.time() - start_time))
out = "suplinucb_s_expost_16M_4.txt"
with open(out, 'w') as outfile:
	json.dump(regret, outfile)

out1 = "s_count_suplinucb_s_expost_16M_4.txt"
with open(out1, 'w') as outfile:
	json.dump(dict_s, outfile)

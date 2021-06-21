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
t1 = 1/3
#number of exploration rounds as given in gatti's paper for single slot (for multiple slot it will change)
tau = int((24**t1) * (T**(2*t1)) * n *((d+1)**t1)* ((math.log(T**(4*t1)))**t1))
#number of exploration round as given devanur and kakade
#tau = int((n**t1)*(T**(2*t1))* (math.sqrt(math.log(n*T))))
#tau =5000
regret = {}
print(tau)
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
print(act_the)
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
################################
'''
#calculating actual mu for each context
act_mu  ={}
act_val ={}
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
for k in range(N):
	train_data = []
	click_data = []
	est_theta = []
	est_mu  = np.zeros(n)
	ctx_arr = ind_cont[k]
	for i in range(n):
		train_data.append([])
		click_data.append([])
	I_t = 0
	for i in range(tau):
		ind = ctx_arr[i]
		x_t = np.array(contexts[ind])
		true_value = act_val[ind] #act_val is multiplication of actual mu and bids
		I_star = np.argmax(true_value)
		rew = bernoulli.rvs(act_mu[ind])
		'''
		reward_vec = click_dat[I_t]
		rew = reward_vec[k][i]
		'''
		regret[i] += true_value[I_star] - true_value[I_t]
		reward_t = rew[I_t]
		train_data[I_t].append(x_t)
		click_data[I_t].append(reward_t)
		I_t +=1
		I_t = I_t %n
	#applying least squares 
	for j in range(n):
		train_j = np.array(train_data[j])
		click_j = np.array(click_data[j])
		train_trans = train_j.transpose()
		t2 = np.linalg.inv(np.matmul(train_trans, train_j))
		t3 = np.matmul(t2, train_trans)
		est_theta.append(np.matmul(t3, click_j))
	est_theta = np.array(est_theta)
	for i in range(tau, T):
		ind = ctx_arr[i]
		x_t = np.array(contexts[ind])
    	#actual click probability based on context with known theta
		true_value = act_val[ind] #act_val is multiplication of actual mu and bids
		I_star = np.argmax(true_value)
		#rew = bernoulli.rvs(act_mu[ind])
		for j in range(n):
			est_mu[j] = np.dot(est_theta[j],x_t)
		I_t = np.argmax(np.multiply(est_mu, bid))
		regret[i] += true_value[I_star] - true_value[I_t]

out = "out_gatti_S_1_n_4.txt"
with open(out, 'w') as outfile:
	json.dump(regret, outfile) 

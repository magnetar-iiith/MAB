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
'''
################################
#Algorithm 
#Initialize
alpha   = 1 
regret  = {}
A       = {}
c       = {}
est_the = {}
################################
#resampling procedure of transforming bids
def resample(bids, t):
	#taking "bid" list as input for resampling
	mu = 1/t
	p = 1/(1 - mu)
	x = []
	d = 1 #discount factor \chi_i
	for j in range(len(bids)):
		g = np.random.uniform(0.0, 1.0)  #gamma_i
		#t2 = np.random.uniform(0.0, 1.0) #sampling with probablity mu
		t = bernoulli.rvs(mu)
		if t == 1 :
			d = g**p
		else :
			d = 1
		re_bid = d*bids[j]
		x.append(re_bid)

	return x
	
def resample_single(bid, t):
	mu = 1/(t+1)
	#mu = 0.001
	p = 1/(1 - mu)
	x = []
	d = 1 #discount factor \chi_i
	g = np.random.uniform(0.0, 1.0)  #gamma_i
	#t2 = np.random.uniform(0.0, 1.0) #sampling with probablity mu
	t = bernoulli.rvs(mu)
	if t == 1 :
		d = g**p
	else :
		d = 1
	return bid*d

def initiate(d, n, bid):
	A       = {}
	c       = {}
	est_the = {}
	inv_arr = {}
	est_mu_plus  = {}
	est_mu_minus = {}
	active_set = {}
	active_set_UB ={}
	for i in range(n):
		A[i]      = np.identity(d)
		c[i]      = np.zeros(d)
		est_the[i]= np.zeros(d)
		est_mu_plus[i]  = bid[i]
		est_mu_minus[i] = 0
		inv_arr[i]= np.linalg.inv(np.identity(d))
		active_set[i] = est_mu_minus[i]
		active_set_UB[i] = est_mu_plus[i]
	return (A, c, est_the, inv_arr, est_mu_plus, est_mu_minus, active_set, active_set_UB)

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

batch_size = 100
for i in range(N):
	A, c, est_the, inv_arr, est_mu_plus, est_mu_minus, active_set, active_set_UB = initiate(d, n, bid)
	ctx_arr = ind_cont[i]
	print(i)
	print("--- %s seconds ---" % (time.time() - start_time))
	counter = 1
	agent = 0 
	sum_A = np.zeros((d, d))
	sum_c = np.zeros(d)
	start_time = time.time()
	max_norm_ctx = 0
	sum_ctx = np.zeros(d)
	#avg_ctx = np.zeros(d)
	max_ctx = np.zeros(d)
	'''
	active_A = []
	active_c = []
	for r in range(n):
		active_A.append(np.zeros(d,d))
		active_c.append(np.zeros(d))
	active_A = np.array(active_A)
	active_c = np.array(active_c)
	flag = 0
	'''
	for j in range(T):
		ind = ctx_arr[j]
		x_t = np.array(contexts[ind])
		sum_ctx += x_t 
		'''
		if np.linalg.norm(x_t) >= max_norm_ctx:
			max_norm_ctx = np.linalg.norm(x_t)
			max_ctx = x_t
		'''
		true_value = act_val[ind] #act_val is multiplication of actual mu and bids
		I_star = np.argmax(true_value)
		
		#generate actual click
		rew = bernoulli.rvs(act_mu[ind])
		'''
		Earlier we were generating the clicks differently for each algorithm now from 
		common file taking the input
		'''
		#agent = j % n
		temp_ind = int((j/batch_size)%n) 
		if temp_ind in active_set :
			I_t = int((j/batch_size)%n)
			if counter == batch_size:
		
				inv_arr[I_t] = np.linalg.inv(A[I_t])
				resampled_bid  = resample_single(bid[I_t], (j+1))
				#active_A[I_t] = inv_
				x_t = sum_ctx/(j+1)
				if est_mu_minus[I_t] < est_mu_plus[I_t] :
					temp_the  = np.matmul(inv_arr[I_t], c[I_t])
					temp_plus = resampled_bid*(np.dot(temp_the, x_t) + (alpha*(math.sqrt(np.matmul(np.matmul(inv_arr[I_t], x_t), x_t)))))
					temp_minus = resampled_bid*(np.dot(temp_the, x_t) - (alpha*(math.sqrt(np.matmul(np.matmul(inv_arr[I_t], x_t), x_t)))))

					if max(temp_minus, est_mu_minus[I_t]) < min(temp_plus, est_mu_plus[I_t]):
						est_mu_plus[I_t] = min(temp_plus, est_mu_plus[I_t])
						est_mu_minus[I_t] = max(temp_minus, est_mu_minus[I_t])
						
					else :
						est_mu_minus[I_t] = (est_mu_minus[I_t] + est_mu_plus[I_t])/ 2
						est_mu_plus[I_t] = (est_mu_minus[I_t] + est_mu_plus[I_t])/ 2
					active_set[I_t] = est_mu_minus[I_t]
					active_set_UB[I_t] = est_mu_plus[I_t]
				counter =1 
			else :
				res = np.reshape(x_t, (1, d))
				res1 = np.reshape(x_t, (d, 1))
				A[I_t] += np.matmul(res1, res)
				c[I_t] += rew[I_t] * x_t
				counter += 1

		else:
			refined_set = []
			est_the_ref = []  ##est theta's of refined set 
			bids_ref    = []  ##bids of refined set
			for key, val in active_set.items():
				index = int(key)
				th    = np.matmul(inv_arr[index], c[index])
				refined_set.append(index)
				est_the_ref.append(th)
				bids_ref.append(bid[index])
			m  = len(refined_set)
			est_mu_ref = np.zeros(m)
			for k in range(m):
			#inv_A      = np.linalg.inv(A[k])
			#act_ind = refined_set[k]
				est_mu_ref[k]  = np.dot(est_the_ref[k], x_t) 
			i_t = np.argmax(np.multiply(est_mu_ref, bids_ref))
			I_t = refined_set[i_t]

		regret[j] += true_value[I_star] - true_value[I_t]
		max_active_LB = max(active_set.values())
		delete_ind =[]	
		for k in active_set:	
				if est_mu_plus[k] < max_active_LB :
					print(k, j,I_star, len(active_set), active_set.keys())
					delete_ind.append(k)
		for k in  delete_ind:
			if k in active_set and len(active_set) > 1:
				del active_set[k]
				del active_set_UB[k]

out = "output_FINAL_expost_v2_1.txt"
with open(out, 'w') as outfile:
	json.dump(regret, outfile) 

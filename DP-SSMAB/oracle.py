import math
from copy import deepcopy

def argmax(iterable):
    return max(enumerate(iterable), key=lambda x: x[1])[0]

def segregate(producers, n_prods, alpha, qualities, constR):
    S1, S2, S3, S4 = [], [], [], []
    for i in range(n_prods):
        prod = producers[i]
        if(qualities[prod.index] >= alpha and getReward(constR,qualities,prod) >= 0):
            S1.append(prod)
        elif(qualities[prod.index] > alpha and getReward(constR, qualities, prod) < 0):
            S2.append(prod)
        elif(qualities[prod.index] < alpha and getReward(constR, qualities, prod) > 0):
            S3.append(prod)
        else:
            S4.append(prod)
    return S1, S2, S3, S4


def allocate(x, prod, quant):
	prod.updateQunatityRemaining(prod.getRemainingCapacity() - quant)
	x[prod.index] += quant
	return x

def getReward(constR,qualities,producer):
    return constR*qualities[producer.index] - producer.getCost()

def dpitt(i,d_te,x_te,x_star,z_te,z_star,G,d_i,qualities,constR):
    if i == len(G) and d_te < 0:
        return x_star, z_star
    if i == len(G) and d_te >= 0:
        if z_te > z_star:
            z_star = z_te
            x_star = x_te
        return x_star, z_star
    x_star_array = []
    z_star_array = []
    x_te_prev = x_te
    for l in range(G[i].getCapacity()+1):
        x_te_prev[G[i].index] = l
        x_te_temp , z_te_temp = dpitt(i=i+1,d_te=d_te + (l*d_i[i]),x_te=x_te_prev,x_star=x_star,z_te=z_te + (l*getReward(constR,qualities,G[i])),z_star =z_star,G=G,d_i=d_i,qualities=qualities,constR=constR)
        x_star_array.append(deepcopy(x_te_temp))
        z_star_array.append(z_te_temp)
    bestIndex = argmax(z_star_array)
    x_star = x_star_array[bestIndex]
    z_star = z_star_array[bestIndex]
    return x_star,z_star


def dpss(producers, alpha, qualityEstimate,constR):
    n_prods = len(producers)
    S1, S2, S3, S4 = segregate(producers, n_prods, alpha, qualityEstimate, constR)
    x = [0 for i in range(n_prods)]
    d = 0

    for prod in S1:
        x = allocate(x, prod,  prod.getCapacity())
        d = d + prod.getCapacity()*(qualityEstimate[prod.index]-alpha)
    G = []
    d_i = []
    for prod in S2:
        G.append(prod)
        d_i.append(qualityEstimate[prod.index] - alpha)
    
    for prod in S3:
        G.append(prod)
        d_i.append(qualityEstimate[prod.index] - alpha)
        
    x_star, z_star =  dpitt(0,d,x,x,0,0,G,d_i,qualityEstimate,constR)
    
    for prod in producers:
        prod.resetRemainingCapacity()

    return x_star

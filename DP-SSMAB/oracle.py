import math
from copy import deepcopy

def argmax(iterable):
    return max(enumerate(iterable), key=lambda x: x[1])[0]

def segregate(producers, n_prods, alpha, qualities, constR):
    S1, S2, S3, S4 = [], [], [], []
    # print(qualities)
    for i in range(n_prods):
        prod = producers[i]
        # print(qualities[prod.index])
        if(qualities[prod.index] >= alpha and getReward(constR,qualities,prod) >= 0):
            S1.append(prod)
        elif(qualities[prod.index] > alpha and getReward(constR, qualities, prod) < 0):
            S2.append(prod)
        elif(qualities[prod.index] < alpha and getReward(constR, qualities, prod) > 0):
            S3.append(prod)
        else:
            S4.append(prod)
    return S1, S2, S3, S4

def isInS4(prod, alpha, qualities, constR):
    if qualities[prod.index] < alpha and getReward(constR,qualities,prod) < 0:
        return True
    return False


def allocate(x, prod, quant,learnerID):
	prod.updateQunatityRemaining(prod.getRemainingCapacity(learnerID) - math.floor(quant),learnerID)
	x[prod.index] += math.floor(quant)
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

def gss(producers, alpha, qualityEstimate, constR, learnerID):
    n_prods = len(producers)
    S1, S2, S3, S4 = segregate(producers, n_prods, alpha, qualityEstimate, constR)
    x = [0 for i in range(n_prods)]
    d = 0
    # print(S1)
    for prod in S1:
        x = allocate(x, prod,  prod.getCapacity(learnerID),learnerID)
        d = d + prod.getCapacity(learnerID)*(qualityEstimate[prod.index]-alpha)
    
    S2.sort(key=lambda x: (constR*qualityEstimate[x.index] - x.getCost())/(alpha-qualityEstimate[x.index]))
    S3.sort(key=lambda x: ((constR*qualityEstimate[x.index] - x.getCost())/(alpha-qualityEstimate[x.index])), reverse=True)

    p, q = 0, 0


    while d > 0 and p < len(S3):
        prod = S3[p]
        w = min(prod.getRemainingCapacity(learnerID), math.ceil(d/(alpha-qualityEstimate[prod.index])))
        x = allocate(x, prod, w,learnerID)
        d -= w*(alpha - qualityEstimate[prod.index])
        if prod.getRemainingCapacity(learnerID) < 1:
            p += 1

    while p < len(S3) and q < len(S2):
        prod2, prod3 = S2[q], S3[p]
        val2, val3 = (constR*qualityEstimate[prod2.index] - prod2.getCost())/(alpha-qualityEstimate[prod2.index]), (constR*qualityEstimate[prod3.index] - prod3.getCost())/(alpha-qualityEstimate[prod3.index])
        # print(val2,val3)
        if val2 <= val3:
            break

        ratio = abs((alpha-qualityEstimate[prod2.index]) / (alpha-qualityEstimate[prod3.index]))
        w2 = prod2.getRemainingCapacity(learnerID)
        w3 = prod2.getRemainingCapacity(learnerID)*ratio
        if(w3 > prod3.getRemainingCapacity(learnerID)):
            w3 = prod3.getRemainingCapacity(learnerID)
            w2 = prod3.getRemainingCapacity(learnerID)/ratio
        # print(prod2.index,alpha-qualityEstimate[prod2.index],w2,w2*(alpha-qualityEstimate[prod2.index]))
        # print(prod3.index,alpha-qualityEstimate[prod3.index],w3,w3*(alpha-qualityEstimate[prod3.index]))
        x = allocate(x, prod2, w2,learnerID)
        x = allocate(x, prod3, w3,learnerID)
        if prod2.getRemainingCapacity(learnerID) == 0:
            q += 1
        if prod3.getRemainingCapacity(learnerID) == 0:
            p += 1

    for prod in producers:
        prod.resetRemainingCapacity(learnerID)
    return x


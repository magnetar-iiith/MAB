import math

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

def dpss(producers, alpha, qualityEstimate,constR):
    n_prods = len(producers)
    S1, S2, S3, S4 = segregate(producers, n_prods, alpha, qualityEstimate, constR)
    x = [0 for i in range(n_prods)]
    d = 0

    for prod in S1:
        x = allocate(x, prod,  prod.getCapacity())
        d = d + prod.getCapacity()*(qualityEstimate[prod.index]-alpha)

    S2.sort(key=lambda x: getReward(constR,qualityEstimate,x)/(alpha-qualityEstimate[x.index]))
    S3.sort(key=lambda x: getReward(constR,qualityEstimate,x)/(alpha-qualityEstimate[x.index]), reverse=True)

    p, q = 0, 0

    while d > 0 and p < len(S3):
        prod = S3[p]
        w = min(prod.getRemainingCapacity(), d/(alpha-qualityEstimate[prod.index]))
        x = allocate(x, prod, w)
        d -= w*(alpha - qualityEstimate[prod.index])
        if prod.getRemainingCapacity() == 0:
            p += 1

    while p < len(S3) and q < len(S2):
        prod2, prod3 = S2[q], S3[p]
        val2 = getReward(constR,qualityEstimate,prod2)/(alpha - qualityEstimate[prod2.index])
        val3 = getReward(constR,qualityEstimate,prod3)/(alpha - qualityEstimate[prod3.index])
        if val2 >= val3:
            break

        ratio = abs((alpha-qualityEstimate[prod2.index]) / (alpha-qualityEstimate[prod3.index]))
        w2 = prod2.getRemainingCapacity()
        w3 = prod2.getRemainingCapacity()*ratio
        if(w3 > prod3.getRemainingCapacity()):
            w3 = prod3.getRemainingCapacity()
            w2 = prod3.getRemainingCapacity()/ratio
        x = allocate(x, prod2, w2)
        x = allocate(x, prod3, w3)
        if prod2.getRemainingCapacity() == 0:
            q += 1
        if prod3.getRemainingCapacity() == 0:
            p += 1
    for prod in producers:
        prod.resetRemainingCapacity()
    return x

import numpy as np
from scipy.stats import bernoulli
class Producer():
    def __init__(self,index,cost,capacity,quality,numberOfLearners):
        self.index = index #Index number of the producer
        # self.__capacity = capacity #Production capacity of the producer
        self.__cost = cost #Cost inccured when selecting the producer
        self.__quality = quality #Mean quality in [0,1], probability with which Q_ij = 1
        self.__capacity = []
        self.__remainingCapacity = [] #Remaining capacity for any particular round
        for c in capacity:
            self.__capacity.append(c)
            self.__remainingCapacity.append(c)

    def returnQualities(self,size): #Returns reward realization of arm pulls
        t = np.random.binomial(size, self.__quality/100, 1)[0]
        return t

    def getCapacity(self,learnerID): #get function for max capacity
        return self.__capacity[learnerID]

    def getCost(self): #get function for cost
        return self.__cost

    def getRemainingCapacity(self,learnerID): #get function for Remaining Capacity
        return self.__remainingCapacity[learnerID]

    def updateQunatityRemaining(self,quantity,learnerID): #updating Remaining Capacity
        self.__remainingCapacity[learnerID] = quantity

    def resetRemainingCapacity(self,learnerID): #Resets the Remaining Capacity to actual capacity
        self.__remainingCapacity[learnerID] = self.__capacity[learnerID]

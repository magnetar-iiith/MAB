import numpy as np
from scipy.stats import bernoulli
class Producer():
    def __init__(self,index,cost,capacity,quality):
        self.index = index #Index number of the producer
        self.__capacity = capacity #Production capacity of the producer
        self.__cost = cost #Cost inccured when selecting the producer
        self.__quality = quality #Mean quality in [0,1], probability with which Q_ij = 1
        self.__remainingCapacity = capacity #Remaining capacity for any particular round
        
    def returnQualities(self,size): #Returns reward realization of arm pulls
        X = bernoulli(self.__quality/100)
        return X.rvs(size)*100

    def getCapacity(self): #get function for max capacity
        return self.__capacity

    def getCost(self): #get function for cost
        return self.__cost

    def getRemainingCapacity(self): #get function for Remaining Capacity
        return self.__remainingCapacity

    def updateQunatityRemaining(self,quantity): #updating Remaining Capacity
        self.__remainingCapacity = quantity

    def resetRemainingCapacity(self): #Resets the Remaining Capacity to actual capacity
        self.__remainingCapacity = self.__capacity

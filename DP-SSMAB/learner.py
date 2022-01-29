import math
from re import S 
from oracle import dpss, gss, isInS4
from random import choices

class Learner():
    def __init__(self,index,numberOfProducers,tau,targetQuality,numberOfLearners,totalRounds):
        self.index = index #Index Number of the learner
        self.tau = min(1,tau)  #Initial rounds
        self.avgQuality = 0 #avgQuality of units procured
        self.numberOfProducers = numberOfProducers
        self.targetQuality = targetQuality #targetQuality of units which will be procured
        self.numberOfTimesArmPulled = [0 for i in range(numberOfProducers)] #Count of number of times an arm is pulled
        self.unitsProcured = [0 for i in range(numberOfProducers)] #Count of units Procured from each of the producer
        self.observedQuality = [0 for i in range(numberOfProducers)] #Sum of realized rewards for each of the producer
        self.ucbCoeff = [1 for i in range(numberOfProducers)] #ucb coeff initilazation for all producers
        self.qualityEstimates = [0 for i in range(numberOfProducers)]   #Emperical current estimate of qualities
        self.ucbEstimates = [0 for i in range(numberOfProducers)]   #UCB estimate of qualities
        self.history = []   #Record of past pulls
        self.externalObservedQualities = [[0 for i in range(numberOfProducers)] for j in range(numberOfLearners)]
        self.externalUnitsProcured = [[0 for i in range(numberOfProducers)] for j in range(numberOfLearners)]
        self.externalNumberOfTimesArmPulled = [[0 for i in range(numberOfProducers)] for j in range(numberOfLearners)]
        self.threshold = 2
        self.numberOfLearners = numberOfLearners
        self.distribution = [[1 for i in range(0,101)] for j in range(numberOfProducers)]
        self.sum = [100 for j in  range(numberOfProducers)]
        self.totalRounds = totalRounds

    def updateUCB(self, currentRound):  # Updating UCB estimates for each of the producer        
        totalQuantity = [0 for i in range(self.numberOfProducers)]
        for j in range(self.numberOfLearners):
            totalQuantity = [totalQuantity[i] + self.externalUnitsProcured[j][i] for i in range(self.numberOfProducers)]
        for i in range(self.numberOfProducers):
            self.ucbCoeff[i] = (math.sqrt((3*math.log(max(2,currentRound/10),5))/(2*max(1,totalQuantity[i]/10))))*100

    # def playAllocationOwn(self,allocation,currentRound,producers): # Observing realization of arm pulls and updating estimates
    #     qualityRealization = []
    #     for i in range(self.numberOfProducers):
    #         realization = producers[i].returnQualities(allocation[i])
    #         qualityRealization.append(realization)
    #         # 
    #         self.unitsProcured[i] += allocation[i]
    #         self.externalUnitsProcured[self.index][i] += allocation[i]
    #         # 
    #         self.numberOfTimesArmPulled[i] += 1
    #         self.externalNumberOfTimesArmPulled[self.index][i] += 1
    #         # 
    #         self.observedQuality[i] += realization
    #         self.externalObservedQualities[self.index][i] += realization
    #         self.distribution[i][int(round(realization*100/max(1,allocation[i])))] += max(0,allocation[i])
    #         self.sum[i] += max(0, round(allocation[i]))
    #         # print(i, round(realization*100/max(1, allocation[i])), allocation[i])
    #     # self.history.append([allocation[i],qualityRealization[i]] for i in range(self.numberOfProducers))
    #     self.updateUCB(currentRound)
    #     self.updateQualityEstimates()
    #     return qualityRealization

    # Observing realization of arm pulls and updating estimates
    def playAllocationOwn(self, allocation, currentRound, producers):
        qualityRealization = []
        for i in range(self.numberOfProducers):
            realization = producers[i].returnQualities(allocation[i])
            qualityRealization.append(realization)
            #
            self.unitsProcured[i] += allocation[i]
            self.externalUnitsProcured[self.index][i] += 10*allocation[i]
            #
            self.numberOfTimesArmPulled[i] += 1
            self.externalNumberOfTimesArmPulled[self.index][i] += 10
            #
            self.observedQuality[i] += realization
            self.externalObservedQualities[self.index][i] += 10*realization
            self.distribution[i][int(
                round(realization*100/max(1, allocation[i])))] += max(0, allocation[i])
            self.sum[i] += max(0, round(allocation[i]))
        self.updateUCB(currentRound)
        self.updateQualityEstimates()
        # return qualityRealization

    # def playAllocationExternal(self,observedQualities,unitsProcured,numberOfTimesArmPulled,currentRound,learnerID): # Updating estimates using other player's realizations
    #     for i in range(self.numberOfProducers):
    #         lcb_internal = self.qualityEstimates[i] - 2*self.ucbCoeff[i]
    #         ucb_internal = self.qualityEstimates[i] + 2*self.ucbCoeff[i]
    #         q = (observedQualities[i])/(max(1,numberOfTimesArmPulled[i]))
    #         if q <= ucb_internal and q >= lcb_internal: 
    #             # print(currentRound)
    #             self.externalObservedQualities[learnerID][i] += observedQualities[i]
    #             self.externalNumberOfTimesArmPulled[learnerID][i] +=  numberOfTimesArmPulled[i]
    #             self.externalUnitsProcured[learnerID][i] += unitsProcured[i]
    #         else:
    #             continue
    #     self.updateUCB(currentRound)
    #     self.updateQualityEstimates()

    def playAllocationExternal(self,observedQualities,unitsProcured,numberOfTimesArmPulled,currentRound,learnerID,producers,constR): # Updating estimates using other player's realizations
        # weight = math.ceil(5*(self.totalRounds - currentRound)/self.totalRounds) 
        weight = 1
        weight2 = 5
        for i in range(self.numberOfProducers):
            if isInS4(producers[i],self.targetQuality,self.ucbEstimates,constR):
                continue
            # if observedQualities[i] >= self.qualityEstimates[i] + weight2*self.ucbCoeff[i] or observedQualities[i] <= self.qualityEstimates[i] - weight2*self.ucbCoeff[i]:
            #     continue
            self.externalObservedQualities[learnerID][i] += weight*observedQualities[i]
            self.externalNumberOfTimesArmPulled[learnerID][i] +=  weight*numberOfTimesArmPulled[i]
            self.externalUnitsProcured[learnerID][i] += weight*unitsProcured[i]
            # realization = observedQualities[i]/max(1, unitsProcured[i])
            # print(realization)
            # self.distribution[i][round(min(100,max(1,int(realization*100))))] += max(0,round(unitsProcured[i]))
            # self.sum[i] += max(0, round(unitsProcured[i]))
        self.updateUCB(currentRound)
        self.updateQualityEstimates()

    def sampleQualities(self,prodIndex):
        x = [i for i in range(1,101)]
        wt = [self.distribution[prodIndex][i] for i in range(1,101)]
        return choices(x,wt)[0]
        # return wt


    def resetUnreported(self):
        for i in range(self.numberOfProducers):
            self.observedQuality[i] = 0
            self.unitsProcured[i] = 0
            self.numberOfTimesArmPulled[i] = 0

    def getOptimalAllocation(self,producers,constR): # Getting optimal allocation based on current ucb estimates using dpss
        allocation = gss(producers,self.targetQuality,self.ucbEstimates,constR,self.index)
        return allocation

    def updateQualityEstimates(self): # Function to update quality estimates and ucb estimates
        totalQuality = [0 for i in range(self.numberOfProducers)]
        totalQuantity = [0 for i in range(self.numberOfProducers)]
        for j in range(self.numberOfLearners):
            totalQuality = [totalQuality[i] + self.externalObservedQualities[j][i] for i in range(self.numberOfProducers)]
            totalQuantity = [totalQuantity[i] + self.externalUnitsProcured[j][i] for i in range(self.numberOfProducers)]
        self.qualityEstimates = [100*(totalQuality[i]/max(1,totalQuantity[i])) for i in range(self.numberOfProducers)]
        self.ucbEstimates = [min(100,self.qualityEstimates[i] + self.ucbCoeff[i]) for i in range(self.numberOfProducers)]
    
    def updateThreshold(self,n):
        # self.threshold += math.ceil(n/math.log(n))
        # self.threshold += math.ceil(math.sqrt(n))
        self.threshold += self.threshold
        # self.threshold = self.threshold
        # self.threshold = pow(2,self.threshold)

    def getThreshold(self):
        return self.threshold



import math 
from oracle import dpss, gss
import copy
class Learner():
    def __init__(self,index,numberOfProducers,tau,targetQuality,numberOfLearners):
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
        self.externalObservedQualities = [[j for i in range(numberOfProducers)] for j in range(numberOfLearners)]
        self.externalUnitsProcured = [[j for i in range(numberOfProducers)] for j in range(numberOfLearners)]
        self.externalNumberOfTimesArmPulled = [[j for i in range(numberOfProducers)] for j in range(numberOfLearners)]
        self.threshold = 2
        self.numberOfLearners = numberOfLearners

    def updateUCB(self, currentRound):  # Updating UCB estimates for each of the producer        
        totalQuantity = [0 for i in range(self.numberOfProducers)]
        for j in range(self.numberOfLearners):
            totalQuantity = [totalQuantity[i] + self.externalUnitsProcured[j][i] for i in range(self.numberOfProducers)]
        for i in range(self.numberOfProducers):
            self.ucbCoeff[i] = (math.sqrt((3*math.log(max(2,currentRound),5))/(2*max(1,totalQuantity[i]))))*100

    def playAllocationOwn(self,allocation,currentRound,producers): # Observing realization of arm pulls and updating estimates
        qualityRealization = []
        for i in range(self.numberOfProducers):
            realization = producers[i].returnQualities(allocation[i])
            qualityRealization.append(realization)
            # 
            self.unitsProcured[i] += allocation[i]
            self.externalUnitsProcured[self.index][i] += allocation[i]
            # 
            self.numberOfTimesArmPulled[i] += 1
            self.externalNumberOfTimesArmPulled[self.index][i] += 1
            # 
            self.observedQuality[i] += realization
            self.externalObservedQualities[self.index][i] += realization
        # self.history.append([allocation[i],qualityRealization[i]] for i in range(self.numberOfProducers))
        self.updateUCB(currentRound)
        self.updateQualityEstimates()
        return qualityRealization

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

    def playAllocationExternal(self,observedQualities,unitsProcured,numberOfTimesArmPulled,currentRound,learnerID): # Updating estimates using other player's realizations
        for i in range(self.numberOfProducers):
            # self.externalObservedQualities[learnerID][i] = copy.deepcopy(observedQualities[i])
            # self.externalNumberOfTimesArmPulled[learnerID][i] =  copy.deepcopy(numberOfTimesArmPulled[i])
            # self.externalUnitsProcured[learnerID][i] = copy.deepcopy(unitsProcured[i])

            self.externalObservedQualities[learnerID][i] = observedQualities[i]
            self.externalNumberOfTimesArmPulled[learnerID][i] =  numberOfTimesArmPulled[i]
            self.externalUnitsProcured[learnerID][i] = unitsProcured[i]
        self.updateUCB(currentRound)
        self.updateQualityEstimates()

    def resetUnreported(self):
        self.observedQualities = [0 for i in range(self.numberOfProducers)]
        self.unitsProcured = [0 for i in range(self.numberOfProducers)]
        self.numberOfTimesArmPulled = [0 for i in range(self.numberOfProducers)]

    def getOptimalAllocation(self,producers,constR): # Getting optimal allocation based on current ucb estimates using dpss
        allocation = gss(producers,self.targetQuality,self.ucbEstimates,constR,self.index)
        return allocation

    def updateQualityEstimates(self): # Function to update quality estimates and ucb estimates
        totalQuality = [0 for i in range(self.numberOfProducers)]
        totalQuantity = [0 for i in range(self.numberOfProducers)]
        for j in range(self.numberOfLearners):
            totalQuality = [totalQuality[i] + self.externalObservedQualities[j][i] for i in range(self.numberOfProducers)]
            totalQuantity = [totalQuantity[i] + self.externalUnitsProcured[j][i] for i in range(self.numberOfProducers)]
        self.qualityEstimates = [100*totalQuality[i]/max(1,totalQuantity[i]) for i in range(self.numberOfProducers)]
        self.ucbEstimates = [min(100,self.qualityEstimates[i] + self.ucbCoeff[i]) for i in range(self.numberOfProducers)]
        # print(self.ucbEstimates)

    def updateThreshold(self,n):
        # self.threshold += math.ceil(n/math.log(n))
        # self.threshold += math.ceil(math.sqrt(n))
        self.threshold += self.threshold
        # self.threshold = self.threshold
        # self.threshold = pow(2,self.threshold)
    def getThreshold(self):
        return self.threshold



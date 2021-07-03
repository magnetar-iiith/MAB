import math 
from oracle import dpss
class Learner():
    def __init__(self,index,numberOfProducers,tau,targetQuality):
        self.index = index #Index Number of the learner
        self.tau = min(1,tau)  #Initial rounds
        self.avgQuality = 0 #avgQuality of units procured
        self.numberOfProducers = numberOfProducers
        self.targetQuality = targetQuality #targetQuality of units which will be procured
        self.numberOfTimesArmPulled = [0 for i in range(numberOfProducers)] #Count of number of times an arm is pulled
        self.unitsProcured = [0 for i in range(numberOfProducers)] #Count of units Procured from each of the producer
        self.observedQuality = [0 for i in range(numberOfProducers)] #Sum of realized rewards for each of the producer
        self.ucbCoeff = [0 for i in range(numberOfProducers)] #ucb coeff initilazation for all producers
        self.qualityEstimates = [0 for i in range(numberOfProducers)]   #Emperical current estimate of qualities
        self.ucbEstimates = [0 for i in range(numberOfProducers)]   #UCB estimate of qualities
        self.history = []   #Record of past pulls

    def updateUCB(self, currentRound):  # Updating UCB estimates for each of the producer
        # self.ucbCoeff = [(math.sqrt((3*math.log(currentRound))/(2*self.numberOfTimesArmPulled[i]))) for i in range(self.numberOfProducers)] 
        self.ucbCoeff = self.ucbCoeff

    def playAllocationOwn(self,allocation,currentRound,producers): # Observing realization of arm pulls and updating estimates
        qualityRealization = []
        for i in range(self.numberOfProducers):
            realization = producers[i].returnQualities(allocation[i])
            qualityRealization.append(sum(realization))
            self.unitsProcured[i] += allocation[i]
            self.numberOfTimesArmPulled[i] += 1
            self.observedQuality[i] += sum(realization)
        self.history.append([allocation[i],qualityRealization[i]] for i in range(self.numberOfProducers))
        self.updateUCB(currentRound)
        self.updateQualityEstimates()
        return qualityRealization

    def playAllocationExternal(self,allocation,currentRound,producers,realizations): # Updating estimates using other player's realizations
        for i in range(self.numberOfProducers):
            realization = realizations[i]
            self.unitsProcured[i] += allocation[i]
            self.numberOfTimesArmPulled[i] += 1
            self.observedQuality[i] += realization
        self.updateUCB(currentRound)
        self.updateQualityEstimates()

    def getOptimalAllocation(self,producers,constR): # Getting optimal allocation based on current ucb estimates using dpss
        allocation = dpss(producers,self.targetQuality,self.ucbEstimates,constR)
        return allocation

    def updateQualityEstimates(self): # Function to update quality estimates and ucb estimates
        self.qualityEstimates = [self.observedQuality[i]/self.unitsProcured[i] for i in range(self.numberOfProducers)]
        self.ucbEstimates = [self.qualityEstimates[i] + self.ucbCoeff[i] for i in range(self.numberOfProducers)]



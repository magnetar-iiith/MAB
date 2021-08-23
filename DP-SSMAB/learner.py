import math 
from oracle import dpss, gss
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
        self.ucbCoeff = [1 for i in range(numberOfProducers)] #ucb coeff initilazation for all producers
        self.qualityEstimates = [0 for i in range(numberOfProducers)]   #Emperical current estimate of qualities
        self.ucbEstimates = [0 for i in range(numberOfProducers)]   #UCB estimate of qualities
        self.history = []   #Record of past pulls
        self.unreportedObservedQualities = [0 for i in range(numberOfProducers)]
        self.unreportedUnitsProcured = [0 for i in range(numberOfProducers)]
        self.unreportedNumberOfTimesArmPulled = [0 for i in range(numberOfProducers)]
        self.threshold = 2

    def updateUCB(self, currentRound):  # Updating UCB estimates for each of the producer
        for i in range(self.numberOfProducers):
            # print(currentRound)
            # print(self.unitsProcured[i])
            self.ucbCoeff[i] = (math.sqrt((3*math.log(max(2,currentRound),5))/(2*max(1,self.unitsProcured[i]))))*100
        # print(self.ucbCoeff)
        # self.ucbCoeff = self.ucbCoeff

    def playAllocationOwn(self,allocation,currentRound,producers): # Observing realization of arm pulls and updating estimates
        qualityRealization = []
        for i in range(self.numberOfProducers):
            realization = producers[i].returnQualities(allocation[i])
            sum_r = sum(realization)
            qualityRealization.append(sum_r)
            # 
            self.unitsProcured[i] += allocation[i]
            self.unreportedUnitsProcured[i] += allocation[i]
            # 
            self.numberOfTimesArmPulled[i] += 1
            self.unreportedNumberOfTimesArmPulled[i] += 1
            # 
            self.observedQuality[i] += sum_r
            self.unreportedObservedQualities[i] += sum_r

        # self.history.append([allocation[i],qualityRealization[i]] for i in range(self.numberOfProducers))
        self.updateUCB(currentRound)
        self.updateQualityEstimates()
        return qualityRealization

    def playAllocationExternal(self,observedQualities,unitsProcured,numberOfTimesArmPulled,currentRound): # Updating estimates using other player's realizations
        for i in range(self.numberOfProducers):
            self.observedQuality[i] += observedQualities[i]
            self.numberOfTimesArmPulled[i] += numberOfTimesArmPulled[i]
            self.unitsProcured[i] += unitsProcured[i]
        self.updateUCB(currentRound)
        self.updateQualityEstimates()

    def resetUnreported(self):
        self.unreportedObservedQualities = [0 for i in range(self.numberOfProducers)]
        self.unreportedUnitsProcured = [0 for i in range(self.numberOfProducers)]
        self.unreportedNumberOfTimesArmPulled = [0 for i in range(self.numberOfProducers)]

    def getOptimalAllocation(self,producers,constR): # Getting optimal allocation based on current ucb estimates using dpss
        allocation = gss(producers,self.targetQuality,self.ucbEstimates,constR,self.index)
        return allocation

    def updateQualityEstimates(self): # Function to update quality estimates and ucb estimates
        self.qualityEstimates = [self.observedQuality[i]/max(1,self.unitsProcured[i]) for i in range(self.numberOfProducers)]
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



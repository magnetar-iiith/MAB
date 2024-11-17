from .helper import regret,rewardRegret,fairnessRegret, addNoise, mean, utilityFunction
from .learner import *
import pandas as pd


class Alg():

    def __init__(self, T, N, M, utilityVar, contextSize, theta, updateCommunicationFunction, commProtocol, key="LinUCB", meritFunc=utilityFunction):
        self.T = T
        self.N = N
        self.M = M
        self.contextSize = contextSize
        self.players = []
        self.theta = theta
        self.key = key
        self.meritFunc = meritFunc
        self.utilityVar = utilityVar
        self.updateCommunicationFunction = updateCommunicationFunction
        self.commProtocol = commProtocol

    def reset(self):
        self.players = []

    def algType(self):
        return self.key 

    def run(self,D,R):
        for t in range(self.T):
            for j,pl in enumerate(self.players):
                D_t = D[j][t]
                # print(np.shape(D_t))
                Y = np.array(R[j][t])
                pickedProbability = pl.pickArm(D_t)
                picked = np.random.choice(np.arange(0,len(D_t)),p=pickedProbability)  
                pl.update(np.array(D_t[picked]),Y[picked])
                pl.updateRegrets(regret(D_t, picked,self.theta) , fairnessRegret(D_t, pickedProbability, self.utilityVar ,self.theta), rewardRegret(D_t, pickedProbability, self.utilityVar, self.theta))
                if pl.communicationCheck():
                    # print(t)
                    x,y = pl.sendData()
                    # print("recieved ",x,y)
                    for i,pl2 in enumerate(self.players):
                        if i != j:
                            x2, y2 = pl2.sendData()
                            # print("recieved ", x2, y2)
                            x += x2
                            y += y2
                    for i,pl2 in enumerate(self.players):
                        pl2.updateExternal(x,y)
        #         if t == self.T-1:
        #             print("Theta_learned : ", pl.theta_learned)
        # print("\n")
                
    def runNoisy(self,D,R):
        for t in range(self.T):
            for j,pl in enumerate(self.players):
                D_t = D[j][t]
                Y = np.array(R[j][t])
                pickedProbability = pl.pickArm(D_t)
                picked = np.random.choice(np.arange(0,len(D_t)),p=pickedProbability)  
                pl.update(np.array(D_t[picked]),Y[picked])
                pl.updateRegrets(regret(D_t, picked,self.theta) , fairnessRegret(D_t, pickedProbability, self.utilityVar ,self.theta), rewardRegret(D_t, pickedProbability, self.utilityVar, self.theta))
                if pl.communicationCheck():
                    x,y = pl.sendDataNoisy()
                    for i,pl2 in enumerate(self.players):
                        if i != j:
                            x2, y2 = pl2.sendDataNoisy()
                            x += x2
                            y += y2
                    for i,pl2 in enumerate(self.players):
                        pl2.updateExternal(x, y)
                # if t == self.T-1:
                #     print("Theta_learned : ", pl.theta_learned, "\n")
        # print("\n")

    def avgRegretHistory(self):
        reg = [pl.regretsTraditional for pl in  self.players]
        fairnessReg = [pl.regretsFairness for pl in self.players]
        rewardReg = [pl.regretsRewardFairness for pl in self.players]
        reg = list(map(mean, zip(*reg)))
        fairnessReg = list(map(mean, zip(*fairnessReg)))
        rewardReg = list(map(mean, zip(*rewardReg)))
        d = {'Round':range(len(reg)),'Reg':reg,'fairnessReg':fairnessReg, 'rewardReg':rewardReg}
        df = pd.DataFrame(data=d)
        df = df.set_index('Round').cumsum()
        return df

    def populatePlayers(self):
        if self.key == "LinUCB":
            for i in range(self.M):
                self.players.append(LinUCB(self.contextSize,self.T,self.M))
        elif self.key == "Federated":
            for i in range(self.M):
                self.players.append(FederatedLeaner(self.contextSize,self.T,self.M,self.updateCommunicationFunction,self.commProtocol))
        elif self.key == "LinUCB_Federated":
            for i in range(self.M):
                self.players.append(LinUCB_Federated(self.contextSize,self.T,self.M,self.updateCommunicationFunction,self.commProtocol))
        elif self.key == "FairX_Federated":
            for i in range(self.M):
                self.players.append(FairX_Federated(self.contextSize,self.T,self.M,self.updateCommunicationFunction,self.commProtocol,self.meritFunc,self.utilityVar))
        elif self.key == "FairX":
            for i in range(self.M):
                self.players.append(FairX(self.contextSize,self.T,self.M,self.meritFunc,self.utilityVar))

                



    

    


        
    

    

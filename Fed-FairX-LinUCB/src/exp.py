from .alg import Alg
import numpy as np
import random
import pandas as pd


def defaultUpdateFunction(x):
    return x*2

class Experiment:
    
    def __init__(self, simulations=1, updateCommunicationFunction=defaultUpdateFunction, T=1, M=1, N=1, utilityVar=1, contextSize=1, commProtocol="FED-FAIRX"):
        self.alg = []
        self.alg_name = []
        self.alg_key = []
        self.max_T = T
        self.max_N = N
        self.max_M = M
        self.utilityVar = utilityVar
        self.contextSize = contextSize
        self.updateCommunicationFunction = updateCommunicationFunction
        self._generate_theta_uniform()
        self._generate_context_uniform()
        self.simulations = simulations
        self.commProtocol = commProtocol

    def _generate_theta_uniform(self):
        self.theta = [np.random.random() for i in range(self.contextSize)]
        # print(" Theta : " , self.theta)

    def overwriteTheta(self,theta): 
        if len(theta) != self.contextSize:
            raise Exception("Invalid size of thetha vector")
        self.theta = theta

    def _generate_context_uniform(self,noise_upper = 5):
        self.D = [[[[np.random.random() for i in range(self.contextSize)] for j in range(self.max_N) ] for t in range(self.max_T)] for pl in range(self.max_M)]
        self.D = np.array(self.D)
        self.R =[[[sum([x*y for x, y in zip(self.D[pl][t][j], self.theta)]) + np.random.normal(0,noise_upper) for j in range(self.max_N)] for t in range(self.max_T)] for pl in range(self.max_M)]
        self.R = np.array(self.R)

    def overwriteContext(self,D,R):
        self.D = D
        self.R = R

    def saveThetaAndContext(self,folder):
        with open(folder + '/details.txt','w') as f:
            f.write('T :' + str(self.max_T) + '\n')
            f.write('N :' + str(self.max_N) + '\n')
            f.write('M :' + str(self.max_M) + '\n')
            f.write('uv :' + str(self.utilityVar) + '\n')
            f.write('simulations :' + str(self.simulations) + '\n')
            f.write('contextSize :' + str(self.contextSize) + '\n')
        np.save(folder+'/D',self.D)
        np.save(folder+'/R',self.R)
        np.save(folder+'/Theta',self.theta)

    def loadThetaAndContext(self,folder):
        self.D = np.load(folder+'/D.npy')
        self.R = np.load(folder+'/R.npy')
        self.theta = np.load(folder+'/Theta.npy')
        # print(self.theta)

    def addAlg(self,algName, algKey):
        alg = Alg(self.max_T,self.max_N,self.max_M, self.utilityVar,self.contextSize, self.theta, self.updateCommunicationFunction, self.commProtocol , algKey)
        alg.populatePlayers()
        self.alg.append(alg)
        self.alg_name.append(algName)

    def addAlgManual(self,algName, algKey,T,M,N):
        alg = Alg(T,N,M, self.utilityVar, self.contextSize, self.theta, self.updateCommunicationFunction, self.commProtocol , algKey)
        self.alg.append(alg)
        self.alg_name.append(algName)
        
    def runExp(self,noise=False):
        # print("Actual Theta : ", self.theta)
        print("Starting Exp run")
        regretHistories = []
        for i,al in enumerate(self.alg):
            regretH = None
            flag = True
            for j in range(self.simulations):
                # print(self.alg_name[i])
                al.reset()
                al.populatePlayers()
                playerIdxs = random.sample(range(0,self.max_M), al.M) 
                D , R = self.D[playerIdxs],self.R[playerIdxs]
                # print(playerIdxs)
                # D , R = self.D[j%(len(self.D)+1-al.M):j%(len(self.D)+1-al.M)+al.M],self.R[j%(len(self.D)+1-al.M):j%(len(self.D)+1-al.M)+al.M]
                if noise == True: 
                    al.runNoisy(D,R)  
                else:
                    al.run(D,R)
                if flag == True:
                    regretH = al.avgRegretHistory()
                    flag = False
                else:
                    regretH.add(al.avgRegretHistory(),fill_value=0)
            regretHistories.append(regretH.div(self.simulations))
        return self.alg_name, regretHistories

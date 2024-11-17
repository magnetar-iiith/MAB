from .privatizer import *
import numpy as np
import math

c = 0.005

class ContextualLearner:

    def __init__(self,contextSize,T,M,lamda=1):
        self.contextSize = contextSize
        self.lamda = lamda
        self.theta_learned = np.array([np.random.random() for i in range(contextSize)])
        self.s_t = lamda*np.eye(contextSize)
        self.u_t = np.zeros(contextSize)
        self.regretsTraditional = []
        self.regretsFairness = []
        self.regretsRewardFairness = []
        self.currentRound = 1
        self.T = T
        self.M = M
        self.beta = 1
        self.deltaT = 1

    def _updateTheta(self):
        self.theta_learned = np.asarray(np.linalg.inv(self.s_t).dot(np.matrix(self.u_t).transpose()).transpose(),dtype='float64').reshape(-1)
        for i,el in enumerate(self.theta_learned):
            self.theta_learned[i] = min(1,max(0, self.theta_learned[i]))

    def _updateDesignMatrix(self,X):
        self.s_t += np.matrix(X).transpose().dot(np.matrix(X))

    def _updateRewardMatrix(self,X,Y):
        # print(self.u_t)
        self.u_t += np.array(X.dot(Y), dtype='float64')

    def _updateBeta(self):
        self.beta = math.sqrt(self.contextSize*math.log(1+self.currentRound/self.contextSize) + 2*math.log(math.pow(self.currentRound,2)/0.02))
        # self.beta = math.sqrt(math.log(self.currentRound))
        # self.beta = 1/math.log(np.linalg.det(self.s_t))

    def update(self,X,Y):
        self._updateDesignMatrix(X)
        self._updateRewardMatrix(X,Y)
        self._updateTheta()
        self._updateBeta()
        self.currentRound += 1
        self.deltaT += 1

    def updateRegrets(self,regret,fairness,reward):
        self.regretsTraditional.append(regret)
        self.regretsFairness.append(fairness)
        self.regretsRewardFairness.append(reward)

    def _estimatedReward(self,X):
        return np.dot(X,self.theta_learned)

    def _calcUCB(self,X):
        s_inv = np.linalg.inv(self.s_t)
        return np.matmul(X, np.matmul(s_inv, X.T))

    def _getEstimates(self,D):
        mus, confidence = [], []
        for x in D:
            mus.append(self._estimatedReward(x))
            confidence.append(self._calcUCB(x))
        return mus, confidence

    def pickArm(self,D):
        prob = [0 for i in D]
        prob[np.random.randint(0,len(D))] = 1
        return prob

    def communicationCheck(self):
        return False



class FederatedLeaner(ContextualLearner):

    def __init__(self,contextSize,T,M,updateCommunicationFunction,commProtocol,lamda=1):
        super().__init__(contextSize,T,M,lamda)
        max_communications = 2*math.ceil(self.T/math.ceil(self.T/(c*self.M*math.pow(self.contextSize,2)*math.pow(math.log(1 + self.T/self.contextSize),2))))
        self.privatizer = Privatizer(self.contextSize,self.M,max_communications)
        self.unsent_s_t = lamda*np.eye(contextSize)
        self.unsent_u_t = np.array([0.00 for i in range(contextSize)])
        self.nextCommunicationRound = 100
        self.updateCommunicationFunction = updateCommunicationFunction 
        self.commProtocol = commProtocol

    # def _updateTheta(self):
    #     self.theta_learned = np.asarray(np.linalg.inv(self.s_t + self.unsent_s_t ).dot(np.matrix(self.u_t + self.unsent_u_t).transpose()).transpose(),dtype='float64').reshape(-1)

    def _updateDesignMatrix(self,X):
        self.s_t += np.matrix(X).transpose().dot(np.matrix(X))
        self.unsent_s_t += np.matrix(X).transpose().dot(np.matrix(X))

    def _updateRewardMatrix(self,X,Y):
        self.u_t += np.array(X.dot(Y), dtype='float64')
        self.unsent_u_t += np.array(X.dot(Y), dtype='float64')


    def communicationCheck(self):
        if self.commProtocol == "FED-LINUCB" and (math.log(max(1,np.linalg.det(self.s_t),2)) - math.log(max(1,np.linalg.det(self.s_t - self.unsent_s_t),2))) >= ((2*self.T*self.contextSize)/(math.log(1 + self.T/self.contextSize, 10) + 1))/self.deltaT:
            return True
        elif self.commProtocol != "FED-LINUCB" and self.currentRound == self.nextCommunicationRound:
            return True
        return False
    
    def updateNextCommunicationRound(self):
        if self.commProtocol == "FED-FAIRX":
            if self.currentRound <= math.ceil(self.T/(c*self.M*math.pow(self.contextSize,2)*math.pow(math.log(1 + self.T/self.contextSize,10),2))):
                self.nextCommunicationRound *= 2
            else:
                self.nextCommunicationRound += math.ceil(self.T/(c*self.M*math.pow(self.contextSize,2)*math.pow(math.log(1 + self.T/self.contextSize,10),2)))
        
        elif self.commProtocol == "TRIVIAL":
            self.nextCommunicationRound += math.ceil(self.T/(c*self.M*math.pow(self.contextSize,2)*math.pow(math.log(1 + self.T/self.contextSize,10),2)))

        elif self.commProtocol == "PFUCB": 
            self.nextCommunicationRound *= 2
        
        else:
            self.deltaT = 1


    def sendData(self):
        x,y =  self.unsent_s_t.copy(), self.unsent_u_t.copy()
        self.privatizer.add_values(x,y)
        self.unsent_s_t = np.zeros((self.contextSize, self.contextSize))
        self.unsent_u_t = np.zeros(self.contextSize)
        self.updateNextCommunicationRound()
        # self.nextCommunicationRound += math.ceil(self.T/(c*self.M*math.pow(self.contextSize,2)*math.pow(math.log(1 + self.T/self.contextSize,10),2)))
        return self.privatizer.get_sum()

    def sendDataNoisy(self):
        x,y =  self.unsent_s_t.copy(), self.unsent_u_t.copy()
        self.privatizer.add_values(x,y)
        self.unsent_s_t = np.zeros((self.contextSize, self.contextSize))
        self.unsent_u_t = np.zeros(self.contextSize)
        print("Communicated in round " + str(self.currentRound))
        self.updateNextCommunicationRound()
        return self.privatizer.get_noisy_sum()

    def updateExternal(self,X,Y):
        self.s_t = X.copy()
        self.u_t = Y.copy()
        self._updateTheta()


class LinUCB(ContextualLearner):

    def __init__(self,contextSize,T,M,lamda=1):
        super().__init__(contextSize,T,M,lamda)


    def pickArm(self, D):
        
        mus, confidence = self._getEstimates(D)
        best_x, best_val = None, -np.inf
        for x, mu, conf in zip(enumerate(D), mus, confidence):
            ucb = mu + conf
            if best_val < ucb:
                best_x, best_val = x[0], ucb
        prob = [0 for i in D]
        prob[best_x] = 1
        return prob

class LinUCB_Federated(FederatedLeaner):

    def __init__(self, contextSize, T, M, updateCommunicationFunction, commProtocol, lamda=1):
        super().__init__(contextSize, T, M, updateCommunicationFunction, commProtocol, lamda)

    def pickArm(self, D):        
        mus, confidence = self._getEstimates(D)
        best_x, best_val = None, -np.inf
        for x, mu, conf in zip(enumerate(D), mus, confidence):
            ucb = mu + conf
            if best_val < ucb:
                best_x, best_val = x[0], ucb
        prob = [0 for i in D]
        prob[best_x] = 1
        return prob

class FairX_Federated(FederatedLeaner):

    def __init__(self, contextSize, T, M, updateCommunicationFunction, commProtocol, utilityFunction, utilityVar, lamda=1):
        super().__init__(contextSize, T, M, updateCommunicationFunction, commProtocol, lamda)
        self.meritFunc = utilityFunction(utilityVar)
        self.utilityVar = utilityVar

     # Gradient function for e^{\lambda * \mu} merit function
    def _gradient(self,D,theta):
        denom = 0
        for context in D:
            y = sum([x*y for x, y in zip(context, theta)])
            denom += self.meritFunc(y)
        denom = pow(denom,2)
        grad = np.zeros(theta.shape)
        for context in D:
            y = sum([x*y for x, y in zip(context, theta)])
            num = self.meritFunc(y)
            num2 = 0
            for context2 in D:
                y2 = sum([x*y for x, y in zip(context2, theta)])
                num2 += y2 * ( self.lamda*y - self.lamda*y2 + 1)
            num = num*num2
            grad = grad + (context*num)
        return grad/denom


    def _projected(self, theta):
        distance = ((self.theta_learned - theta).dot(self.s_t)).dot((self.theta_learned - theta).transpose())
        if distance < math.sqrt(self.beta):
            return theta
        else:
            diff = theta - self.theta_learned
            for i in range(len(theta)):
                theta[i] = self.theta_learned[i] + (math.sqrt(self.beta)/distance)*diff[i]
            return theta
    
    def PGD(self,D,steps=7,alpha=0.1):
        theta_init = np.copy(self.theta_learned)
        for _ in range(steps):
            grad = self._gradient(D,theta_init)
            err = 0.01
            if np.linalg.norm(grad) < err:
                return theta_init
            theta_init += alpha * grad 
            theta_init = self._projected(theta_init)
        return theta_init

    def pickArm(self, D):        
        theta_t = self.PGD(D)
        rewards = [sum([x*y for x, y in zip(context, theta_t)]) for context in D]
        p  = [self.meritFunc(rew)/sum([self.meritFunc(re) for re in rewards]) for rew in rewards]
        return p


class FairX(ContextualLearner):

    def __init__(self,contextSize,T,M,utilityFunction,utilityVar,lamda=1):
        super().__init__(contextSize,T,M,lamda)
        self.meritFunc = utilityFunction(utilityVar)
        self.utilityVar = utilityVar

    # Gradient function for e^{\lambda * \mu} merit function
    def _gradient(self,D,theta):
        denom = 0
        for context in D:
            y = sum([x*y for x, y in zip(context, theta)])
            denom += self.meritFunc(y)
        denom = pow(denom,2)
        grad = np.zeros(theta.shape)
        for context in D:
            y = sum([x*y for x, y in zip(context, theta)])
            num = self.meritFunc(y)
            num2 = 0
            for context2 in D:
                y2 = sum([x*y for x, y in zip(context2, theta)])
                num2 += y2 * ( self.lamda*y - self.lamda*y2 + 1)
            num = num*num2
            grad = grad + (context*num)
        return grad/denom

    def _projected(self, theta):
        distance = ((self.theta_learned - theta).dot(self.s_t)).dot((self.theta_learned - theta).transpose())
        if distance < math.sqrt(self.beta):
            return theta
        else:
            diff = theta - self.theta_learned
            for i in range(len(theta)):
                theta[i] = self.theta_learned[i] + (math.sqrt(self.beta)/distance)*diff[i]
            return theta
    
    def PGD(self,D,steps=7,alpha=0.1):
        theta_init = np.copy(self.theta_learned)
        for _ in range(steps):
            grad = self._gradient(D,theta_init)
            err = 0.01
            if np.linalg.norm(grad) < err:
                return theta_init
            theta_init += alpha * grad 
            theta_init = self._projected(theta_init)
        return theta_init

    def pickArm(self, D):        
        theta_t = self.PGD(D)
        rewards = [sum([x*y for x, y in zip(context, theta_t)]) for context in D]
        p  = [self.meritFunc(rew)/sum([self.meritFunc(re) for re in rewards]) for rew in rewards]
        return p

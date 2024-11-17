from src.exp import Experiment


T = 100000
N = 10
M = 40
utilityVar = 10
contextSize = 5
simulations = 5

testExperiment = Experiment(simulations=simulations, T=T, M=M, N=N,
                            contextSize=contextSize, utilityVar=utilityVar, commProtocol="FED-FAIRX")
testExperiment.loadThetaAndContext("env-file")
testExperiment.addAlg("FairX_40", "FairX")
testExperiment.addAlgManual("FairX_Federated_10", "FairX_Federated",T, 10, N)
testExperiment.addAlgManual("FairX_Federated_20", "FairX_Federated",T, 20, N)
testExperiment.addAlgManual("FairX_Federated_30", "FairX_Federated",T, 30, N)
testExperiment.addAlgManual("FairX_Federated_40", "FairX_Federated",T, 40, N)

# testExperiment.saveThetaAndContext("env-file")


# name, dfs = testExperiment.runExp(noise=True)
name, dfs = testExperiment.runExp(noise=False)


for i,df in enumerate(dfs):
    df.to_csv('result-folder' + name[i], header=True, index=True)

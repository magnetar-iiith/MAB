from src.exp import Experiment
import pandas as pd
import numpy as np


T = 100000 
N = 10 
M = 40 
utilityVar = 10 
contextSize = 5 
simulations = 5
testExperiment = Experiment(simulations=simulations, T=T, M=M, N=N,
                            contextSize=contextSize, utilityVar=utilityVar, commProtocol="FED-FAIRX")

testExperiment.saveThetaAndContext("env-folder-path")

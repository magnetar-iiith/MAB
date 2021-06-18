# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from random import randint

""" Saving graphs """
dest_folder = "./GraphsDP/"

""" main code """
N = 10  # Number of workers
T = 100  # Number of tasks
Budget = list(range(1, 11))
# Budget = [3]
factor = 100
for i in range(len(Budget)):
    Budget[i] = Budget[i] * 100

worst_approx_ratio = 0  # Opt / Algo
average_approx_ratio = 0  # Opt / Algo

"""# Finding Best Arm"""


def f(superarm):
    vi = 0
    for arm in superarm:
        vi += arm[value]
    return vi


def c(superarm):
    ci = 0
    for arm in superarm:
        ci += arm[cost]
    return ci


""" 2-approx Greedy Algorithm"""


def greedy_algo(Worker, B):
    Set_of_superarms = []
    for t in range(T):
        Superarm_for_task_t = []
        Set_of_superarms.append(Superarm_for_task_t)

    i = 0
    t = 0
    while i < N:
        if Worker[i][cost] <= B:
            if len(Set_of_superarms[t]) > 0 and Set_of_superarms[t][-1] == Worker[i]:
                i += 1
                continue
            Set_of_superarms[t].append(Worker[i])
            B -= Worker[i][cost]
            t = (t + 1) % T
        else:
            i += 1

    Reward = 0
    for t in range(T):
        Reward += f(Set_of_superarms[t])
    return Reward


""" Optimal DP Algorithm """


def dp_algo(Worker, B):

    """For any task"""
    dp = [[0 for _ in range(B + 1)] for _ in range(N)]
    Worker.sort(key=lambda x: x[cost], reverse=False)

    for i in range(0, N):
        for b in range(B + 1):
            for t in range(T + 1):
                if Worker[i][cost] * t > b:
                    break
                dp[i][b] = max(
                    dp[i][b], Worker[i][value] * t + dp[i - 1][b - Worker[i][cost] * t]
                )
    return dp[N - 1][B]


""" Run multiple times """
NUMBER_OF_ITERATIONS = 1000
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    Worker = []
    id = 0
    value = 1
    cost = 2
    bangperbuck = 3
    for i in range(N):
        mu_i = randint(factor // 10, factor)
        c_i = randint(factor // 10, factor)
        Worker.append([i + 1, mu_i, c_i, round(mu_i / c_i, 5)])
    # print(Worker)

    """ based on mu_i/c_i """
    Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
    Reward_from_Greedy_Algorithm = []
    for B in Budget:
        Reward_from_Greedy_Algorithm.append(greedy_algo(Worker, B))

    Reward_from_DP_Algorithm = []
    for B in Budget:
        Reward_from_DP_Algorithm.append(dp_algo(Worker, B))

    for i in range(len(Budget)):

        worst_approx_ratio = max(
            worst_approx_ratio,
            round(Reward_from_DP_Algorithm[i] / Reward_from_Greedy_Algorithm[i], 5),
        )
        average_approx_ratio += round(
            Reward_from_DP_Algorithm[i] / Reward_from_Greedy_Algorithm[i], 5
        )

    """ Plotting the Graphs and saving them """
    plt.plot(Budget, Reward_from_Greedy_Algorithm, label="bangperbuck")
    plt.plot(Budget, Reward_from_DP_Algorithm, label="dp")

    plt.xlabel("Budget")
    plt.ylabel("Reward")
    plt.title("Comparing Rewards")
    plt.legend()
    plt.savefig(dest_folder + str(iter + 1) + ".jpg")
    plt.clf()


print()
print("WORST CASE RATIOS:")
print("based on bangperbuck =", worst_approx_ratio)
print()

print("AVERAGE CASE RATIOS:")
print(
    "based on bangperbuck =",
    round(average_approx_ratio / (NUMBER_OF_ITERATIONS * len(Budget)), 5),
)
print()


""" Saving meta data about the experiment to file """
f = open(dest_folder + "worst_output.txt", "w")
f.write("N = " + str(N))
f.write("\n")
f.write("T = " + str(T))
f.write("\n")
f.write("Budget = " + str(Budget))
f.write("\n")
f.write("NUMBER_OF_ITERATIONS = " + str(NUMBER_OF_ITERATIONS))
f.write("\n")
f.write("worst_approx_ratio = " + str(worst_approx_ratio))
f.write("\n")
f.write("average_approx_ratio = " + str(average_approx_ratio))
f.write("\n")
f.close()

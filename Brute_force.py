# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from random import random, triangular, randint, uniform
from math import sqrt, log, exp
import operator

# """ debug """

""" Saving graphs """
dest_folder = "./GraphsDP/"

# """ Taking Worst Cases """
# workers1 = []
# ratio1 = 1
# bud1 = 0

# workers2 = []
# ratio2 = 1
# bud2 = 0

# workers3 = []
# ratio3 = 1
# bud3 = 0


""" main code """
N = 2  # Number of workers
T = 2  # Number of tasks
Budget = list(range(1, 101))
# Budget = [3]
factor = 100
for i in range(len(Budget)):
    Budget[i] = Budget[i] * 100
max_optimal_reward = 0  # To compare regret with
optimal_play = []  # To compare at the end

# worst_approx_ratio1 = 0  # Opt / Algo
# worst_approx_ratio2 = 0  # Opt / Algo
worst_approx_ratio3 = 0  # Opt / Algo
# worst_approx_ratioDP = 0  # Opt / Algo

# aver_approx_ratio1 = 0  # Opt / Algo
# aver_approx_ratio2 = 0  # Opt / Algo
aver_approx_ratio3 = 0  # Opt / Algo
# aver_approx_ratioDP = 0  # Opt / Algo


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

    flag = 0
    for i in range(0, N):
        for b in range(B + 1):
            if flag == 1:
                flag = 0
                break
            for t in range(T + 1):
                if Worker[i][cost] * t > b:
                    flag = 1
                    break
                # dp[i][b] = max(
                #     dp[i][b],
                #     sum(sorted(Worker[i][value])[:t])
                #     + dp[i - 1][b - Worker[i][cost] * t],
                # )
                dp[i][b] = max(
                    dp[i][b], Worker[i][value] * t + dp[i - 1][b - Worker[i][cost] * t]
                )
    return dp[N - 1][B]


# """ Brute Force """


# def get_all_superarms(Worker):
#     Superarms = []
#     for i in range(N):
#         Superarms.extend(list(combinations(Worker, i + 1)))
#     return Superarms


# def brute_force(
#     All_superarms,
#     selected_superarms,
#     tasks_done,
#     cost_incurred,
#     reward_of_selected_superarms,
#     B,
# ):

#     global T
#     global max_optimal_reward
#     global optimal_play
#     global total_cost_incurred

#     if reward_of_selected_superarms > max_optimal_reward:
#         max_optimal_reward = reward_of_selected_superarms
#         optimal_play = selected_superarms
#         total_cost_incurred = cost_incurred

#     if tasks_done >= T:
#         return

#     for superarm in All_superarms:
#         if cost_incurred + c(superarm) <= B:
#             updated_selected_superarms = selected_superarms[:]
#             updated_selected_superarms.append(superarm)
#             brute_force(
#                 All_superarms,
#                 updated_selected_superarms,
#                 tasks_done + 1,
#                 cost_incurred + c(superarm),
#                 reward_of_selected_superarms + f(superarm),
#                 B,
#             )


""" Run multiple times """
NUMBER_OF_ITERATIONS = 10
for k in range(NUMBER_OF_ITERATIONS):
    # if k == 0 or (k + 1) %  == 0:
    print("Iteration", str(k + 1))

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

    total_cost_incurred = 0

    # All_superarms = get_all_superarms(Worker)

    # Reward_from_Brute_Force = []
    # for B in Budget:
    # max_optimal_reward = 0
    # optimal_play = []
    # total_cost_incurred = 0
    # brute_force(All_superarms, [], 0, 0, 0, B)
    # # print("BRUTE FORCE\n")
    # # print(max_optimal_reward)
    # Reward_from_Brute_Force.append(max_optimal_reward)
    # # print(optimal_play)

    # """ based on mu_i """
    # Worker.sort(key=lambda x: x[value], reverse=True)
    # Reward_from_Algorithm1 = []
    # for B in Budget:
    #     Reward_from_Algorithm1.append(greedy_algo(Worker, B))

    # """ based on c_i """
    # Worker.sort(key=lambda x: x[cost], reverse=False)
    # Reward_from_Algorithm2 = []
    # for B in Budget:
    #    Reward_from_Algorithm2.append(greedy_algo(Worker, B))

    """ based on mu_i/c_i """
    Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
    Reward_from_Algorithm3 = []
    for B in Budget:
        Reward_from_Algorithm3.append(greedy_algo(Worker, B))

    Reward_from_AlgorithmDP = []
    for B in Budget:
        Reward_from_AlgorithmDP.append(dp_algo(Worker, B))

    for i in range(len(Budget)):

        # worst_approx_ratio1 = max(
        #     worst_approx_ratio1,
        #     round(Reward_from_AlgorithmDP[i] / Reward_from_Algorithm1[i], 5),
        # )
        # if worst_approx_ratio1 > ratio1:
        #     workers1 = Worker
        #     ratio1 = worst_approx_ratio1
        #     bud1 = Budget[i]
        # aver_approx_ratio1 += round(
        #     Reward_from_AlgorithmDP[i] / Reward_from_Algorithm1[i], 5
        # )

        # worst_approx_ratio2 = max(
        #     worst_approx_ratio2,
        #     round(Reward_from_AlgorithmDP[i] / Reward_from_Algorithm2[i], 5),
        # )
        # if worst_approx_ratio2 > ratio2:
        #     workers2 = Worker
        #     ratio2 = worst_approx_ratio2
        #     bud2 = Budget[i]
        # aver_approx_ratio2 += round(
        #     Reward_from_AlgorithmDP[i] / Reward_from_Algorithm2[i], 5
        # )

        worst_approx_ratio3 = max(
            worst_approx_ratio3,
            round(Reward_from_AlgorithmDP[i] / Reward_from_Algorithm3[i], 5),
        )
        # if worst_approx_ratio3 > ratio3:
        #     workers3 = Worker
        #     ratio3 = worst_approx_ratio3
        #     bud3 = Budget[i]
        aver_approx_ratio3 += round(
            Reward_from_AlgorithmDP[i] / Reward_from_Algorithm3[i], 5
        )

    # worst_approx_ratioDP = max(
    #     worst_approx_ratioDP,
    #     round(Reward_from_Brute_Force[i] / Reward_from_AlgorithmDP[i], 5),
    # )
    # if worst_approx_ratioDP > ratioDP:
    #     workersDP = Worker
    #     ratioDP = worst_approx_ratioDP
    #     budDP = Budget[i]
    # aver_approx_ratioDP += round(
    #     Reward_from_Brute_Force[i] / Reward_from_AlgorithmDP[i], 5
    # )

    """ Plotting the Graphs and saving them """
    # plt.plot(Budget, Reward_from_Brute_Force, label='brute')
    # plt.plot(Budget, Reward_from_Algorithm1, label="value")
    # plt.plot(Budget, Reward_from_Algorithm2, label="cost")
    plt.plot(Budget, Reward_from_Algorithm3, label="bangperbuck")
    plt.plot(Budget, Reward_from_AlgorithmDP, label="dp")

    plt.xlabel("Budget")
    plt.ylabel("Reward")
    plt.title("Comparing Rewards")
    plt.legend()
    plt.savefig(dest_folder + str(k + 1) + ".jpg")
    plt.clf()


print()
print("WORST CASE RATIOS:")
# print("based on value =", worst_approx_ratio1)
# print("based on cost =", worst_approx_ratio2)
print("based on bangperbuck =", worst_approx_ratio3)
# print("dp algorithm =", worst_approx_ratioDP)
print()

print("AVERAGE CASE RATIOS:")
# print(
#     "based on value =",
#     round(aver_approx_ratio1 / (NUMBER_OF_ITERATIONS * len(Budget)), 5),
# )
# print(
#     "based on cost =",
#     round(aver_approx_ratio2 / (NUMBER_OF_ITERATIONS * len(Budget)), 5),
# )
print(
    "based on bangperbuck =",
    round(aver_approx_ratio3 / (NUMBER_OF_ITERATIONS * len(Budget)), 5),
)
# print(
#     "dp algorithm =",
#     round(aver_approx_ratioDP / (NUMBER_OF_ITERATIONS * len(Budget)), 5),
# )
print()


# """ Saving worst output to file """
# f = open("worst_output.txt", "w")
# f.write("Based on value")
# f.write("\n")
# f.write(str(ratio1))
# f.write("\n")
# f.write(str(bud1))
# f.write("\n")
# f.write(str(workers1))
# f.write("\n")
# f.write("\n")
# f.write("\n")

# f.write("Based on cost")
# f.write("\n")
# f.write(str(ratio2))
# f.write("\n")
# f.write(str(bud2))
# f.write("\n")
# f.write(str(workers2))
# f.write("\n")
# f.write("\n")
# f.write("\n")

# f.write("Based on bangperbuck")
# f.write("\n")
# f.write(str(ratio3))
# f.write("\n")
# f.write(str(bud3))
# f.write("\n")
# f.write(str(workers3))
# f.write("\n")
# f.write("\n")
# f.write("\n")


# f.write("Using DP")
# f.write("\n")
# f.write(str(ratioDP))
# f.write("\n")
# f.write(str(budDP))
# f.write("\n")
# f.write(str(workersDP))
# f.write("\n")
# f.write("\n")
# f.write("\n")
# f.close()

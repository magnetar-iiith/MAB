# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from random import randint, triangular
from math import sqrt

""" Saving graphs """
dest_folder = "./GraphsUCB/"

""" main code """
N = 10  # Number of workers
T = 30  # Number of tasks
Budget = list(range(10, 10001, 10))
# Budget = [320]
factor = 10
alpha = 1

worst_approx_ratio = 0  # Opt / Algo
average_approx_ratio = 0  # Opt / Algo

"""# Finding Best Arm"""


def f(superarm):
    vi = 0
    for arm in superarm:
        vi += arm[value]
    return vi


def f2(superarm_values):
    vi = 0
    for val in superarm_values:
        vi += val
    return vi


def c(superarm):
    ci = 0
    for arm in superarm:
        ci += arm[cost]
    return ci


""" 2-approx Greedy Algorithm"""


def greedy_algo(Worker, B, T):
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
    return Reward, Set_of_superarms


""" Optimal DP Algorithm """


def dp_algo(Worker, B):

    """For any task"""
    dp = [[0 for _ in range(B + 1)] for _ in range(N)]
    Worker.sort(key=lambda x: x[cost], reverse=False)

    N_i = [0 for _ in range(N + 1)]
    for i in range(0, N):
        for b in range(B + 1):
            for t in range(T + 1):
                if Worker[i][cost] * t > b:
                    break
                dp[i][b] = max(
                    dp[i][b], Worker[i][value] * t + dp[i - 1][b - Worker[i][cost] * t]
                )
    return dp[N - 1][B]


""" UCB helper functions """


def observe(Worker, i):
    return min(int(triangular(factor // 10, factor + 1, Worker[i][value])), factor)


def update_estimate(mu_hat, observed_val, N_selected_count):
    # IN DP IT HAS TO BE INT
    return (mu_hat * N_selected_count + observed_val) / (N_selected_count + 1)


""" Oracle """
NUMBER_OF_ITERATIONS = 100
Regret_Greedy = [0 for _ in range(len(Budget))]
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

    Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
    Reward_from_Greedy_Algorithm = []
    # Reward_from_DP_Algorithm = []
    for b in range(len(Budget)):
        reward, _ = greedy_algo(Worker, Budget[b], T)
        Reward_from_Greedy_Algorithm.append(reward)
        # Reward_from_DP_Algorithm.append(dp_algo(Worker, Budget[b]))

        N_selected_count = [1 for _ in range(N)]
        mu_hat = [0 for _ in range(N)]
        budget_consumed = 0
        Selected_workers_UCB = []

        t = 0
        for i in range(N):
            if budget_consumed + Worker[i][cost] <= Budget[b]:
                mu_hat[i] = observe(Worker, i)
                budget_consumed += Worker[i][cost]
        Rewards_UCB = f2(mu_hat)

        for t in range(1, T):
            Estimated_Worker = Worker
            for i in range(N):
                Estimated_Worker[i][value] = mu_hat[i] + sqrt(
                    alpha * (t + 1) / N_selected_count[i]
                )
            _, selected_superarms = greedy_algo(
                Estimated_Worker, Budget[b] - budget_consumed, T - t
            )
            Selected_workers_UCB.append(selected_superarms[0])
            observed_reward = []
            for arm in selected_superarms[0]:
                observed_val = observe(Worker, arm[id] - 1)
                observed_reward.append(observed_val)
                mu_hat[arm[id] - 1] = update_estimate(
                    mu_hat[arm[id] - 1], observed_val, N_selected_count[arm[id] - 1]
                )
                budget_consumed += Worker[arm[id] - 1][cost]
                N_selected_count[arm[id] - 1] += 1
            Rewards_UCB += f2(observed_reward)

        Regret_Greedy[b] = (Regret_Greedy[b] * (b) + (reward - Rewards_UCB)) / (b + 1)


""" Plotting the Graphs and saving them """
plt.plot(Budget, Regret_Greedy, label="greedy ucb")
# plt.plot(Budget, Reward_from_DP_Algorithm, label="dp")
# print(Regret_Greedy)
# print(Reward_from_Greedy_Algorithm)

plt.xlabel("Budget")
plt.ylabel("Regret")
plt.title("UCB wrt B")
plt.legend()
plt.savefig(dest_folder + "ucb_greedy" + ".jpg")
plt.clf()


""" Saving meta data about the experiment to file """
f = open(dest_folder + "meta_data.txt", "w")
f.write("N = " + str(N))
f.write("\n")
f.write("T = " + str(T))
f.write("\n")
f.write("\n")
f.write("Budget = " + str(Budget))
f.write("\n")
f.write("\n")
f.write("Regret_Greedy = " + str(Regret_Greedy))
f.write("\n")
f.write("\n")
f.write("Reward_from_Greedy_Algorithm = " + str(Reward_from_Greedy_Algorithm))
f.write("\n")
f.close()

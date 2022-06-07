import matplotlib.pyplot as plt
from random import randint, triangular, uniform
from math import sqrt, log
from copy import deepcopy
from scipy.optimize import linprog

""" Saving graphs """
dest_folder = "./GraphsBwK/"

""" Enumerating Indices """
id = 0
value = 1
cost = 2
bangperbuck = 3

""" Ratios """
worst_approx_ratio = 0  # Opt / Algo
average_approx_ratio = 0  # Opt / Algo

"""# Finding Best Arm"""


def f(superarm):
    vi = 0
    for arm in superarm:
        vi += arm[value]
    return round(vi, 5)


def f2(superarm_values):
    vi = 0
    for val in superarm_values:
        vi += val
    return round(vi, 5)


def c(superarm):
    ci = 0
    for arm in superarm:
        ci += arm[cost]
    return ci


""" 2-approx Greedy Algorithm"""


def greedy_algo(Worker, N, B, T):

    if T <= 0 or B <= 0:
        return 0, [[]]

    Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
    Set_of_superarms = []
    for t in range(T):
        Set_of_superarms.append([])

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
    return round(Reward, 5), Set_of_superarms


""" Optimal DP Algorithm """


def dp_algo(Worker, N, B, T):

    if T <= 0 or B <= 0:
        return 0, [[]]

    """For any task"""
    dp = [[0 for _ in range(B + 1)] for _ in range(N)]
    max_val_at = [[0 for _ in range(B + 1)] for _ in range(N)]
    freq = [0 for _ in range(N)]
    Worker.sort(key=lambda x: x[cost], reverse=False)

    for i in range(0, N):
        for b in range(B + 1):
            for t in range(T + 1):
                if Worker[i][cost] * t > b:
                    break
                if Worker[i][value] * t + dp[i - 1][b - Worker[i][cost] * t] > dp[i][b]:
                    dp[i][b] = Worker[i][value] * t + dp[i - 1][b - Worker[i][cost] * t]
                    max_val_at[i][b] = t

    """ Get Allocation """
    rem_bud = B
    for i in range(N - 1, -1, -1):
        freq[i] = max_val_at[i][rem_bud]
        rem_bud -= Worker[i][cost] * freq[i]

    Set_of_superarms = []
    for t in range(T):
        Set_of_superarms.append([])
    for i in range(N):
        for t in range(freq[i]):
            Set_of_superarms[t].append(Worker[i])

    return round(dp[N - 1][B], 5), Set_of_superarms


""" Optimal LP solution """


def optlp(Worker, N, B, T):

    # LinProg of type
    # min cT.x
    # st A.x <= b
    # 0 <= x <= T

    c = [0 for _ in range(N)]
    b = [0 for _ in range(N + 1)]
    A = [[0 for _ in range(N)] for _ in range(N + 1)]

    b[0] = B
    for i in range(N):
        c[i] = -Worker[i][value]
        b[i + 1] = T
        A[0][i] = Worker[i][cost]
        A[i + 1][i] = 1

    res = linprog(c, A_ub=A, b_ub=b, bounds=[0, T])
    return -res.fun


""" UCB helper functions """


def observe(Worker, i):
    # return round(triangular(factor / 10, factor, Worker[i][value]), 5)
    rand_val = uniform(0, 1)
    if rand_val > Worker[i][value]:
        return 1
    else:
        return 0


def update_estimate(mu_hat, observed_val, N_selected_count):
    return round((mu_hat * N_selected_count + observed_val) / (N_selected_count + 1), 5)


""" Unknown Setting Algorithms """

""" UCB """


def UCB(N, T, B, Worker, batch_size, alpha, factor, oracle):
    # print("Greedy")
    N_selected_count = [1 for _ in range(N)]
    mu_hat = [0 for _ in range(N)]
    budget_consumed = 0

    """ Initialization Step """
    t = 0
    Rewards_UCB = 0
    expected_observed_reward = []
    for i in range(N):
        if budget_consumed + Worker[i][cost] <= B:
            mu_hat[i] = observe(Worker, i)
            budget_consumed += Worker[i][cost]
            expected_observed_reward.append(Worker[i][value])
    Rewards_UCB = f2(expected_observed_reward)

    """ Iterative Step """
    for t in range(1, T, batch_size):
        Estimated_Worker = deepcopy(Worker)
        for i in range(N):
            Estimated_Worker[i][value] = round(
                min(mu_hat[i] + sqrt(alpha * log(t + 1) / N_selected_count[i]), factor),
                5,
            )
            Estimated_Worker[i][bangperbuck] = round(
                Estimated_Worker[i][value] / Estimated_Worker[i][cost], 5
            )
        Estimated_Worker.sort(key=lambda x: x[id], reverse=False)
        if oracle == "greedy":
            _, selected_superarms = greedy_algo(
                Estimated_Worker, N, B - budget_consumed, T - t
            )
        elif oracle == "dp":
            _, selected_superarms = dp_algo(
                Estimated_Worker, N, B - budget_consumed, T - t
            )
        for task_number in range(batch_size):
            if task_number >= len(selected_superarms):
                break
            expected_observed_reward = []
            for arm in selected_superarms[task_number]:
                observed_val = observe(Worker, arm[id])
                expected_observed_reward.append(Worker[arm[id]][value])
                mu_hat[arm[id]] = update_estimate(
                    mu_hat[arm[id]], observed_val, N_selected_count[arm[id]]
                )
                budget_consumed += Worker[arm[id]][cost]
                N_selected_count[arm[id]] += 1
            Rewards_UCB += f2(expected_observed_reward)
        # print(N_selected_count)

    # print(Rewards_UCB)
    return Rewards_UCB


""" Epsilon Greedy """


def epsilon_greedy(idx, N, T, B, Worker, explore_budget, oracle):
    mu_hat = [0 for _ in range(N)]
    budget_consumed = 0
    t = 0
    Rewards_Budget_Separated = 0

    """ explore """
    cum_cost = 0
    for i in range(N):
        cum_cost += Worker[i][cost]
    while cum_cost + budget_consumed <= explore_budget and t < T:
        expected_observed_reward = []
        for i in range(N):
            observed_val = observe(Worker, i)
            expected_observed_reward.append(Worker[i][value])
            mu_hat[i] = update_estimate(mu_hat[i], observed_val, t)
        Rewards_Budget_Separated += f2(expected_observed_reward)
        t += 1
        budget_consumed += cum_cost

    """ exploit """
    Estimated_Worker = deepcopy(Worker)
    for i in range(N):
        Estimated_Worker[i][value] = mu_hat[i]
        Estimated_Worker[i][bangperbuck] = round(
            Estimated_Worker[i][value] / Estimated_Worker[i][cost], 5
        )
    if oracle == "greedy":
        _, exploit_allocation = greedy_algo(
            Estimated_Worker, N, B - budget_consumed, T - t
        )
    elif oracle == "dp":
        _, exploit_allocation = dp_algo(Estimated_Worker, N, B - budget_consumed, T - t)
    for superarm in exploit_allocation:
        expected_observed_reward = []
        for arm in superarm:
            expected_observed_reward.append(Worker[arm[id]][value])
        Rewards_Budget_Separated += f2(expected_observed_reward)
    return Rewards_Budget_Separated


""" Comb semi-bandits with knapsacks """


def rad2(x, m, N, T):
    c_conf = 0.001
    alpha = c_conf * log(N * (N + 1) * T)
    return sqrt(alpha * x / m) + alpha / m


def lp_sol(N, B_e, Worker):

    # LinProg of type
    # min cT.x
    # st A.x <= b
    # 0 <= x <= 1

    c = [0 for _ in range(N)]
    b = [B_e]
    A = [[0 for _ in range(N)] for _ in range(1)]

    for i in range(N):
        c[i] = -Worker[i][value]
        A[0][i] = Worker[i][cost]

    res = linprog(c, A_ub=A, b_ub=b, bounds=[0, 1])
    return res.x


def csb_w_knapsack(Worker, N, B, T):

    # print("CSB with Knapsack")
    epsilon = 0

    N_selected_count = [1 for _ in range(N)]
    mu_hat = [0 for _ in range(N)]
    Reward = 0
    tot_cost = 0
    for i in range(N):
        mu_hat[i] = observe(Worker, i)
        tot_cost += Worker[i][cost]
        Reward += Worker[i][value]
    B -= tot_cost
    tot_cost = 0

    for t in range(1, T):
        Estimated_Worker = deepcopy(Worker)
        # Step 1
        for i in range(N):
            Estimated_Worker[i][value] = round(
                min(mu_hat[i] + rad2(mu_hat[i], N_selected_count[i], N, T), 1), 5
            )
        # Step 2
        x = lp_sol(N, B * (1 - epsilon) / T, Estimated_Worker)
        # Step 3
        # Step 4
        round_cost = 0
        for i in range(N):
            if (
                uniform(0, 1) <= x[i]
                and tot_cost + Worker[i][cost] <= B
                and round_cost + Worker[i][cost] <= B * (1 - epsilon) / T
            ):
                tot_cost += Worker[i][cost]
                round_cost += Worker[i][cost]
                Reward += Worker[i][value]
                # print(Estimated_Worker)
                observed_val = observe(Estimated_Worker, i)
                mu_hat[i] = update_estimate(
                    mu_hat[i],
                    observed_val,
                    N_selected_count[i],
                )
                N_selected_count[i] += 1

        # print(N_selected_count)

    # print(Reward)
    return Reward


def csb_w_knapsack_totB(Worker, N, B, T):

    # print("CSB with Knapsack")
    epsilon = 0

    N_selected_count = [1 for _ in range(N)]
    mu_hat = [0 for _ in range(N)]
    Reward = 0
    tot_cost = 0
    for i in range(N):
        mu_hat[i] = observe(Worker, i)
        tot_cost += Worker[i][cost]
        Reward += Worker[i][value]
    B -= tot_cost
    tot_cost = 0

    for t in range(1, T):
        Estimated_Worker = deepcopy(Worker)
        # Step 1
        for i in range(N):
            Estimated_Worker[i][value] = round(
                min(mu_hat[i] + rad2(mu_hat[i], N_selected_count[i], N, T), 1), 5
            )
        # Step 2
        x = lp_sol(N, B * (1 - epsilon) / T, Estimated_Worker)
        # Step 3
        # Step 4
        for i in range(N):
            if uniform(0, 1) <= x[i] and tot_cost + Worker[i][cost] <= B:
                tot_cost += Worker[i][cost]
                Reward += Worker[i][value]
                # print(Estimated_Worker)
                observed_val = observe(Estimated_Worker, i)
                mu_hat[i] = update_estimate(
                    mu_hat[i],
                    observed_val,
                    N_selected_count[i],
                )
                N_selected_count[i] += 1

        # print(N_selected_count)

    # print(Reward)
    return Reward


""" Reward from BwK algortihm """


def rad(nu, N, T):
    C_rad = N * (N + 1) * T
    return sqrt(C_rad * nu / N) + C_rad / N


def rew(Worker, N, Budget, T, alpha):

    # Setting

    # print("LP")
    B = min(Budget, T)

    C = [[0 for _ in range(N)] for _ in range(N + 1)]
    for i in range(N):
        C[0][i] = (Worker[i][cost]) * (B / Budget)
        C[i + 1][i] = B / T

    N_selected_count = [1 for _ in range(N)]
    mu_hat = [0 for _ in range(N)]
    Reward = 0
    tot_cost = 0

    # Initialize

    v = [1 for _ in range(N + 1)]

    epsilon = sqrt(log(N + 1) / B)

    for t in range(N):
        observed_val = observe(Worker, t)
        mu_hat[t] = observed_val
        Reward += Worker[t][value]
        tot_cost += Worker[t][cost]

    # Iterative

    for t in range(N, T * N, N):
        Estimated_Worker = deepcopy(Worker)
        for i in range(N):
            Estimated_Worker[i][value] = round(
                min(mu_hat[i] + rad(mu_hat[i], N_selected_count[i], T), 1), 5
            )
            Estimated_Worker[i][bangperbuck] = 0
            for j in range(N + 1):
                Estimated_Worker[i][bangperbuck] += C[j][i] * v[j]
            Estimated_Worker[i][bangperbuck] = round(
                Estimated_Worker[i][value] / Estimated_Worker[i][bangperbuck], 5
            )

        Estimated_Worker.sort(key=lambda x: x[bangperbuck], reverse=True)
        will_consume_budget = round(tot_cost, 5)

        flag = True
        for i in range(N):
            arm = Estimated_Worker[i]
            if N_selected_count[arm[id]] < T:
                if will_consume_budget + Worker[arm[id]][cost] <= Budget:
                    flag = False
                    observed_val = observe(Worker, arm[id])
                    mu_hat[arm[id]] = update_estimate(
                        mu_hat[arm[id]],
                        observed_val,
                        N_selected_count[arm[id]],
                    )
                    N_selected_count[arm[id]] += 1
                    Reward += Worker[arm[id]][value]
                    tot_cost += Worker[arm[id]][cost]
                    times_selected_max = min(
                        (B - will_consume_budget) // Worker[arm[id]][cost], T * N - t
                    )
                    will_consume_budget += round(
                        Worker[arm[id]][cost] * times_selected_max, 5
                    )

                    for j in range(N + 1):
                        v[j] = v[j] * ((1 + epsilon) ** (C[j][i]))

        # print(N_selected_count)

        if flag is True:
            break

    # print(Reward)
    return Reward


""" Plotting the Graphs and saving them """


def write_metadata_to_file(
    filename, RHS, Regret, Regret_csb, Regret_csb_totB, Regret_Greedy
):
    f = open(filename, "w")

    # f.write("N = " + str(N))
    # f.write("\n")
    # f.write("Tasks = " + str(Tasks))
    # f.write("\n")
    # f.write("NUMBER_OF_ITERATIONS = " + str(NUMBER_OF_ITERATIONS))
    # f.write("\n")
    # f.write("\n")
    # f.write("Budget = " + str(Budget))
    # f.write("\n")
    # f.write("\n")
    f.write("RHS_Term = " + str(RHS))
    f.write("\n")
    f.write("\n")
    f.write("Regret = " + str(Regret))
    f.write("\n")
    f.write("\n")
    f.write("Regret_csb = " + str(Regret_csb))
    f.write("\n")
    f.write("\n")
    f.write("Regret_csb_totB = " + str(Regret_csb_totB))
    f.write("\n")
    f.write("\n")
    f.write("Regret_Greedy = " + str(Regret_Greedy))
    f.write("\n")
    f.write("\n")

    # f.write("Regret_Greedy = " + str(Regret_Greedy))
    # f.write("\n")
    # f.write("\n")
    # f.write("Regret_epsilon = " + str(Regret_Budget_Separated_Greedy))
    # f.write("\n")
    # f.write("\n")
    # f.write("Reward_from_Greedy_Algorithm = " + str(Reward_from_Greedy_Algorithm))
    # f.write("\n")
    # f.write("\n")

    # if dp_enabled is True:
    #     f.write("Regret_DP = " + str(Regret_DP))
    #     f.write("\n")
    #     f.write("\n")
    #     f.write("Regret_epsilon = " + str(Regret_Budget_Separated_DP))
    #     f.write("\n")
    #     f.write("\n")
    #     f.write("Reward_from_DP_Algorithm = " + str(Reward_from_DP_Algorithm))
    #     f.write("\n")

    f.close()

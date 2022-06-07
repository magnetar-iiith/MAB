import matplotlib.pyplot as plt
from random import randint, triangular, uniform
from math import sqrt, log, exp
from copy import deepcopy
from scipy.optimize import linprog

""" Saving graphs """
dest_folder = "./Graphs/"

""" Enumerating Indices """
id = 0
value = 1
cost = 2
bangperbuck = 3

""" Global Variables """
norm = 2
inf = 1000000000
factor = 0.2  # coverage
bounding_box = [[inf, inf], [-inf, -inf]]  # bottom-left, top-right

""" Printing the Superarms in an Easy-to-Read Manner """


def print_superarms(allocation):

    for superarm in allocation:
        arms = []
        for arm in superarm:
            arms.append(arm[id])
        print(sorted(arms))


""" Calculating f() """


def f(superarm, circles=[], oracle="norm"):
    if len(superarm) == 0:
        return 0
    if oracle == "norm":
        vi = 0
        for arm in superarm:
            vi += pow(arm[value], norm)
        return round(pow(vi, 1 / norm), 5)

    if oracle == "circle":

        # factor = 0.3  ### factor 0 to 0.7 gives somewhat varying results for N = 10. What to choose?
        total_trials = (
            100000  ### Very little difference on increasing total_trials beyond 1000000
        )

        N = len(circles)
        total_area = (bounding_box[1][1] - bounding_box[0][1]) * (
            bounding_box[1][0] - bounding_box[0][0]
        )
        inside = 0
        for trial in range(total_trials):
            x = round(uniform(bounding_box[0][0], bounding_box[1][0]), 5)
            y = round(uniform(bounding_box[0][1], bounding_box[1][1]), 5)

            flag = 0
            for arm in superarm:
                circle = circles[arm[id]]
                if ((x - circle[0]) ** 2 + (y - circle[1]) ** 2) <= (circle[2] ** 2):
                    flag = 1
                    break

            inside += flag
        return round(total_area * inside / total_trials, 5)


""" Greedy Algorithms """


def get_bounding_box(circles):

    for circle in circles:
        bounding_box[0][0] = min(bounding_box[0][0], circle[0] - circle[2])
        bounding_box[0][1] = min(bounding_box[0][1], circle[1] - circle[2])
        bounding_box[1][0] = max(bounding_box[1][0], circle[0] + circle[2])
        bounding_box[1][1] = max(bounding_box[1][1], circle[1] + circle[2])


def greedy_algo(Worker, N, B, T, oracle, circles=[]):

    """Invalid Input"""
    if T <= 0 or B <= 0:
        return 0, [[]]

    Set_of_superarms = [
        [] for _ in range(T)
    ]  # The t-th row gives the t-th superarm selected by the algorithm

    get_bounding_box(
        circles
    )  # Create the smallest bounding box based on the given circles. This is the smallest rectangle such that no circle has any part outside of the rectangle. Helps in better accuracy on estimating area of figure (overlapping circles)
    Reward = 0  # Total Reward achieved by the algorithm

    if oracle == "greedy_bpb":

        """Sort in descending order of bangperbuck"""
        Worker.sort(key=lambda x: x[bangperbuck], reverse=True)

        """ If worker i has been assigned till task t < T, start assigning worker (i+1) from task (t+1) instead of from task 1 """
        """ Easy to see why -  if all workers are assigned to only one task, we want to spread them out instead of assigning all to task 1 """
        i = 0
        t = 0
        while i < N:
            if Worker[i][cost] <= B:
                """Do not assign a worker to the same task twice"""
                """ If a superarm is non-empty, check that the last assigned arm is not the same arm we want to assign now """
                """ If the last assigned arm is the same as the current arm, we have already assigned the arm to every task and we should move to the next arm """
                if (
                    len(Set_of_superarms[t]) > 0
                    and Set_of_superarms[t][-1] == Worker[i]
                ):
                    i += 1
                    continue
                """ Assign the worker to the task and update remaining budget """
                Set_of_superarms[t].append(Worker[i])
                B -= Worker[i][cost]
                t = (t + 1) % T
            else:
                i += 1

        """ Find the f() value of each superarm and add them up for the total reward """
        for t in range(T):
            Reward += f(Set_of_superarms[t], circles, "circle")

    elif oracle == "new":

        Worker.sort(key=lambda x: x[id], reverse=False)
        picked = [0 for _ in range(N)]
        values = []
        selected_arm = 0
        for _ in range(N):
            change = 0
            selected_arm = -1
            for worker in Worker:
                if picked[worker[id]] == 0 and B >= worker[cost]:
                    mod_values = deepcopy(values)
                    mod_values.append(worker[value])
                    if (f2(mod_values) - f2(values)) / worker[cost] > change:
                        change = (f2(mod_values) - f2(values)) / worker[cost]
                        selected_arm = worker[id]
            if selected_arm == -1:
                break
            picked[selected_arm] = 1
            values.append(Worker[selected_arm][value])
            B -= Worker[selected_arm][cost]

        # print(picked)
        # print(Worker)

        # for i in range(N):
        #     for t in range(picked[i]):
        #         Set_of_superarms[t].append(Worker[i])

        # for t in range(T):
        #     Reward += f(Set_of_superarms[t])

        for i in range(N):
            if picked[i] == 1:
                Set_of_superarms[0].append(Worker[i])
        Reward += f(Set_of_superarms[0])

        # for worker in Worker:
        #     mod_values = [worker[value]]
        #     if f2(mod_values) > Reward:
        #         Reward = f2(mod_values)
        #         Set_of_superarms[0] = [worker]

        Reward *= T

    elif oracle == "marginal_equaldist":

        """Reset: Sort based on id in order to prevent bias (order may get changed depending on the other algorithms being called)"""
        Worker.sort(key=lambda x: x[id], reverse=False)

        picked = [
            0 for _ in range(N)
        ]  # i-th entry denotes the number of times arm i has been selected. Initialized to 0
        selected_superarm = []  # Superarm selected at every round
        selected_order = (
            []
        )  # Keeps track of all arms that have been selected. Use this subset to select the next arm that maximizes marginal unit-cost increase
        selected_arm = (
            -1
        )  # A flag that gives the index of selected arm. -1 implies that no arm has been selected

        t = 0
        while True:
            marginal_increase = 0  # Marginal unit-cost increase in f(). Select the arm that maximizes it
            selected_arm = -1
            current_value = f(
                selected_superarm, circles, "circle"
            )  # Store current f() value as computing f() is time consuming
            """ For each worker that has not yet been selected, calculate the marginal unit-cost increase in f() and select the worker which maximizes it """
            for worker in Worker:
                if picked[worker[id]] == 0 and B >= worker[cost]:
                    """Temporarily add the worker to the superarm to compute f(). Remove after computing"""
                    selected_superarm.append(worker)
                    new_value = f(selected_superarm, circles, "circle")
                    del selected_superarm[-1]
                    """ Select the arm which maximizes marginal unit-cost increase """
                    if (new_value - current_value) / worker[cost] > marginal_increase:
                        marginal_increase = (new_value - current_value) / worker[cost]
                        selected_arm = worker[id]
            """ If no arm has been selected for round t, no arm will be selected for round t'>t. Exit the loop """
            if selected_arm == -1:
                break
            """ We want to greedily assign the selected arm to as many superarms as budget permits """
            """ Update the number of times that arm is selected, and update remaining budget accordingly """
            picked[selected_arm] = min(T, B // Worker[selected_arm][cost])
            selected_superarm.append(Worker[selected_arm])
            selected_order.append(selected_arm)
            B -= Worker[selected_arm][cost] * picked[selected_arm]

        """ If worker i' has been assigned till task t < T, start assigning worker (i'+1) from task (t+1) instead of from task 1 """
        """ Easy to see why -  if all workers are assigned to only one task, we want to spread them out instead of assigning all to task 1 """
        t = 0
        for i in selected_order:
            while picked[i] > 0:
                Set_of_superarms[t].append(Worker[i])
                t = (t + 1) % T
                picked[i] -= 1

        """ Find the f() value of each superarm and add them up for the total reward """
        for t in range(T):
            Reward += f(Set_of_superarms[t], circles, "circle")

    elif oracle == "new3":

        Worker.sort(key=lambda x: x[id], reverse=False)
        picked = [0 for _ in range(N)]
        Set_of_superarms = [[] for _ in range(T)]
        selected_arm = -1

        t = 0
        while True:
            change = 0
            selected_arm = [-1, -1]  # Arm, Task
            marginal_increment = [[0, -1] for _ in range(N)]
            for worker in Worker:
                marginal_increment[worker[id]] = [0, -1]
                if picked[worker[id]] < T and B >= worker[cost]:
                    decide_task = deepcopy(Set_of_superarms)
                    for task in range(T):
                        decide_task[task].append(worker)
                        if marginal_increment[worker[id]][0] < f(decide_task[task]) - f(
                            Set_of_superarms[task]
                        ):
                            marginal_increment[worker[id]][0] = f(
                                decide_task[task]
                            ) - f(Set_of_superarms[task])
                            marginal_increment[worker[id]][1] = task
                if change < marginal_increment[worker[id]][0]:
                    change = marginal_increment[worker[id]][0]
                    selected_arm = [worker[id], marginal_increment[worker[id]][1]]
            if selected_arm[0] == -1:
                break
            picked[selected_arm[0]] += 1
            Set_of_superarms[selected_arm[1]].append(Worker[selected_arm[0]])
            B -= Worker[selected_arm[0]][cost]

        for t in range(T):
            Reward += f(Set_of_superarms[t])

    elif oracle == "new4":

        Worker.sort(key=lambda x: x[id], reverse=False)
        Set_of_superarms = [[] for _ in range(T)]
        selected_arm = -1

        t = 0
        while True:
            selected_arm = -1
            marginal_increment = 0  # Arm, Value
            selected_task = [-1, inf]  # Task, Value
            for t in range(T):
                if f(Set_of_superarms[t]) < selected_task[1]:
                    selected_task[1] = f(Set_of_superarms[t])
                    selected_task[0] = t

            remaining_workers = []
            for worker in Worker:
                if worker not in Set_of_superarms[selected_task[0]]:
                    remaining_workers.append(worker)

            for worker in remaining_workers:
                if B >= worker[cost]:
                    decide_worker = deepcopy(Set_of_superarms[selected_task[0]])
                    decide_worker.append(worker)
                    if (
                        marginal_increment
                        < (f(decide_worker) - f(Set_of_superarms[selected_task[0]]))
                        / worker[cost]
                    ):
                        marginal_increment = (
                            f(decide_worker) - f(Set_of_superarms[selected_task[0]])
                        ) / worker[cost]
                        selected_arm = worker[id]
            if selected_arm == -1:
                break
            Set_of_superarms[selected_task[0]].append(Worker[selected_arm])
            B -= Worker[selected_arm][cost]

        for t in range(T):
            Reward += f(Set_of_superarms[t])

    elif oracle == "marginal_single":  # new4

        """Reset: Sort based on id in order to prevent bias (order may get changed depending on the other algorithms being called)"""
        Worker.sort(key=lambda x: x[id], reverse=False)
        selected_arm = (
            -1
        )  # A flag that gives the index of selected arm. -1 implies that no arm has been selected

        t = 0
        while True:
            selected_arm = -1
            marginal_increment = 0  # Marginal unit-cost increase in f(). Select the arm that maximizes it
            selected_task = [
                -1,
                inf,
            ]  # Treat as a (Task, Value) tuple. Will select the superarm (corresponding to task) with the lowest f() value and note its value
            """ Select the superarm with the lowest f() value and note its value """
            for t in range(T):
                superarm_value = f(
                    Set_of_superarms[t], circles, "circle"
                )  # Store the f() value of superarm as computing it is time consuming
                if superarm_value < selected_task[1]:
                    selected_task[1] = superarm_value
                    selected_task[0] = t

            """ Consider only the workers that are not already in the selected superarm (with lowest f() value) """
            remaining_workers = []
            for worker in Worker:
                if worker not in Set_of_superarms[selected_task[0]]:
                    remaining_workers.append(worker)

            """ For each remaining worker as noted above, calculate the marginal unit-cost increase in f() and select the worker which maximizes it """
            for worker in remaining_workers:
                if B >= worker[cost]:
                    """Temporarily add the worker to the superarm to compute f(). Remove after computing"""
                    Set_of_superarms[selected_task[0]].append(worker)
                    new_value = f(Set_of_superarms[selected_task[0]], circles, "circle")
                    del Set_of_superarms[selected_task[0]][-1]
                    """ Select the arm which maximizes marginal unit-cost increase """
                    if (
                        marginal_increment
                        < (new_value - selected_task[1]) / worker[cost]
                    ):
                        marginal_increment = (new_value - selected_task[1]) / worker[
                            cost
                        ]
                        selected_arm = worker[id]
            """ If no arm has been selected for round t, no arm will be selected for round t'>t. Exit the loop """
            if selected_arm == -1:
                break
            """ Assign the selected worker to the selected task and update remaining budget """
            Set_of_superarms[selected_task[0]].append(Worker[selected_arm])
            B -= Worker[selected_arm][cost]

        """ Find the f() value of each superarm and add them up for the total reward """
        for t in range(T):
            Reward += f(Set_of_superarms[t], circles, "circle")

    return round(Reward, 5), Set_of_superarms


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
    rand_val = uniform(0, 1)
    if rand_val > Worker[i][value]:
        return 1
    else:
        return 0


def update_estimate(mu_hat, observed_val, N_selected_count):
    return round((mu_hat * N_selected_count + observed_val) / (N_selected_count + 1), 5)


""" Unknown Setting Algorithms """

""" UCB """


def UCB(N, T, B, Worker, alpha, oracle, circles=[]):

    """Initializing Variables"""
    N_selected_count = [
        1 for _ in range(N)
    ]  # i-th entry denotes the number of times arm i has been selected. Initialized to 1 as each arm is selected in the first superarm (Initialization Step)
    mu_hat = [0 for _ in range(N)]  # i-th entry denotes the UCB value of arm i
    budget_consumed = 0

    """ Initialization Step """
    Worker.sort(key=lambda x: x[id], reverse=False)
    t = 0
    Rewards_UCB = 0  # Total Reward
    selected_superarm = []  # Superarm selected for the given task
    for i in range(N):
        if budget_consumed + Worker[i][cost] <= B:
            mu_hat[i] = observe(Worker, i)
            budget_consumed += Worker[i][cost]
            selected_superarm.append(Worker[i])
    """ Initialize total reward as the reward from the first superarm """
    Rewards_UCB = f(selected_superarm, circles, "circle")

    """ Iterative Step """
    for t in range(1, T):

        selected_superarm = []  # Initialized to empty array at the start of every task

        """Work with a deepcopy of the Worker so that data in Worker remains unchanged"""
        Estimated_Worker = deepcopy(Worker)
        for i in range(N):
            """Use UCB value for EstimatedWorker instead of actual value from Worker"""
            Estimated_Worker[i][value] = round(
                min(mu_hat[i] + sqrt(alpha * log(t + 1) / N_selected_count[i]), 1),
                5,
            )
            Estimated_Worker[i][bangperbuck] = round(
                Estimated_Worker[i][value] / Estimated_Worker[i][cost], 5
            )
        """ Reset: Sort based on id in order to prevent bias (order may get changed depending on the other algorithms being called) """
        Estimated_Worker.sort(key=lambda x: x[id], reverse=False)
        """ Make oracle call to the corresponding greedy algorithm with remaining B, T and estimated values of Worker """
        _, allocation = greedy_algo(
            Estimated_Worker, N, B - budget_consumed, T - t, oracle
        )

        # print("For task " + str(t))
        # print(allocation[0])
        """ Only consider the superarm assigned to the first task out of the remaining tasks """
        """ "allocation" gives the allocation for all remaining tasks. We are interested only in the first of those """
        for arm in allocation[0]:
            """Playing an arm lets us observe the arm and update its estimate accordingly"""
            observed_val = observe(Worker, arm[id])
            selected_superarm.append(Worker[arm[id]])
            mu_hat[arm[id]] = update_estimate(
                mu_hat[arm[id]], observed_val, N_selected_count[arm[id]]
            )
            """ Update budget and the number of times an arm has been pulled """
            budget_consumed += Worker[arm[id]][cost]
            N_selected_count[arm[id]] += 1
        """ Calculate reward for this superarm and update total reward """
        Rewards_UCB += f(selected_superarm, circles, "circle")

    # print(N_selected_count)
    # print(Rewards_UCB)
    return Rewards_UCB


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
    filename,
    OPT_Greedy_old,
    OPT_Greedy_new2,
    OPT_Greedy_new4,
    Regret_Greedy_old,
    Regret_Greedy_new2,
    Regret_Greedy_new4,
):
    f = open(filename, "w")

    # f.write("N = " + str(N))
    # f.wri.te("\n")
    # f.write("Tasks = " + str(Tasks))
    # f.write("\n")
    # f.write("NUMBER_OF_ITERATIONS = " + str(NUMBER_OF_ITERATIONS))
    # f.write("\n")
    # f.write("\n")
    # f.write("Budget = " + str(Budget))
    # f.write("\n")
    # f.write("\n")
    f.write("OPT_Greedy_old = " + str(OPT_Greedy_old))
    f.write("\n")
    f.write("\n")
    f.write("OPT_Greedy_new2 = " + str(OPT_Greedy_new2))
    f.write("\n")
    f.write("\n")
    f.write("OPT_Greedy_new4 = " + str(OPT_Greedy_new4))
    f.write("\n")
    f.write("\n")
    f.write("Regret_Greedy_old = " + str(Regret_Greedy_old))
    f.write("\n")
    f.write("\n")
    f.write("Regret_Greedy_new2 = " + str(Regret_Greedy_new2))
    f.write("\n")
    f.write("\n")
    f.write("Regret_Greedy_new4 = " + str(Regret_Greedy_new4))
    f.write("\n")
    f.write("\n")

    f.close()

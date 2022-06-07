from CommonFunctions import *

""" Set Parameters """
# N = 2  # Number of workers
# T = 100  # Number of tasks
# Budget = list(range(10, 1001, 10))
# NUMBER_OF_ITERATIONS = 5
factor = 1
alpha = 5
batch_size = 1
submodular_setting = True

""" Debug / Test. Uncomment line to overwrite existing value """
Number_of_arms = list(range(2, 31, 1))  # Number of workers
T = 50  # Number of tasks
B = 100  # Budget
NUMBER_OF_ITERATIONS = 100

Regret_Greedy = [0 for _ in range(len(Number_of_arms))]
Regret_csb = [0 for _ in range(len(Number_of_arms))]
Regret_csb_totB = [0 for _ in range(len(Number_of_arms))]
Regret = [0 for _ in range(len(Number_of_arms))]
RHS = [0 for _ in range(len(Number_of_arms))]

""" Repeated Experiment """
for iter in range(NUMBER_OF_ITERATIONS):
    print("Iteration", str(iter + 1))

    for n in range(len(Number_of_arms)):

        """Setting up the worker"""
        Worker = []
        for i in range(Number_of_arms[n]):
            mu_i = round(uniform(factor / 10, factor), 5)
            c_i = round(uniform(factor / 10, factor), 5)
            Worker.append([i, mu_i, c_i, round(mu_i / c_i, 5)])

        if submodular_setting:
            OPT_Greedy, _ = greedy_algo(
                Worker, Number_of_arms[n], B, T, submodular_setting
            )
            Regret_Greedy[n] += round(
                (
                    OPT_Greedy
                    - UCB(
                        Number_of_arms[n],
                        T,
                        B,
                        Worker,
                        batch_size,
                        alpha,
                        factor,
                        "greedy",
                        submodular_setting,
                    )
                ),
                5,
            )
        else:
            OPT_LP = optlp(Worker, Number_of_arms[n], B, T)

            Regret_csb[n] += round(
                (OPT_LP - csb_w_knapsack(Worker, Number_of_arms[n], B, T)) / OPT_LP, 5
            )

            Regret_csb_totB[n] += round(
                (OPT_LP - csb_w_knapsack_totB(Worker, Number_of_arms[n], B, T))
                / OPT_LP,
                5,
            )

            Regret[n] += round(
                (OPT_LP - rew(Worker, Number_of_arms[n], B, T, alpha)) / OPT_LP, 5
            )

            Regret_Greedy[n] += round(
                (
                    OPT_LP
                    - UCB(
                        Number_of_arms[n],
                        T,
                        B,
                        Worker,
                        batch_size,
                        alpha,
                        factor,
                        "greedy",
                    )
                )
                / OPT_LP,
                5,
            )

            d = Number_of_arms[n] + 1
            RHS[n] += round(
                (
                    sqrt(log(d * T))
                    * (
                        sqrt(Number_of_arms[n] * OPT_LP)
                        + OPT_LP * sqrt(Number_of_arms[n] / B)
                    )
                    + Number_of_arms[n] * log(d * T) * log(T)
                )
                / OPT_LP,
                5,
            )

    # write_metadata_to_file(
    #     "it" + str(iter) + ".txt",
    #     RHS,
    #     Regret,
    #     Regret_csb,
    #     Regret_csb_totB,
    #     Regret_Greedy,
    # )


for n in range(len(Number_of_arms)):
    if not submodular_setting:
        RHS[n] = round(RHS[n] / NUMBER_OF_ITERATIONS, 5)
        Regret[n] = round(Regret[n] / NUMBER_OF_ITERATIONS, 5)
        Regret_csb[n] = round(Regret_csb[n] / NUMBER_OF_ITERATIONS, 5)
        Regret_csb_totB[n] = round(Regret_csb_totB[n] / NUMBER_OF_ITERATIONS, 5)
    Regret_Greedy[n] = round(Regret_Greedy[n] / NUMBER_OF_ITERATIONS, 5)

""" Plotting the Graphs and saving them """


def plot_graph():
    # plt.plot(Budget, RHS, label="RHS")
    if not submodular_setting:
        plt.plot(Number_of_arms, Regret, label="bwk-lp-ucb")
        plt.plot(Number_of_arms, Regret_csb, label="csb-knapsack ucb")
        plt.plot(Number_of_arms, Regret_csb_totB, label="csb-knapsack-totB ucb")
    plt.plot(Number_of_arms, Regret_Greedy, label="cbwk-greedy-ucb")
    plt.xlabel("Number of arms")
    plt.ylabel("Regret")
    plt.title("Regret wrt N")
    plt.legend()
    plt.savefig(dest_folder + "regret_N" + ".jpg")
    plt.clf()


plot_graph()

# """ Saving meta data about the experiment to file """


def write_metadata_to_file(filename):
    f = open(filename, "w")

    f.write("N = " + str(Number_of_arms))
    f.write("\n")
    f.write("T = " + str(T))
    f.write("\n")
    f.write("\n")
    f.write("Budget = " + str(B))
    f.write("\n")
    f.write("NUMBER_OF_ITERATIONS = " + str(NUMBER_OF_ITERATIONS))
    f.write("\n")
    f.write("\n")
    if not submodular_setting:
        f.write("RHS_Term = " + str(RHS))
        f.write("\n")
        f.write("\n")
        f.write("BwK = " + str(Regret))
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

    f.close()


# write_metadata_to_file(dest_folder + "regret_N.txt")

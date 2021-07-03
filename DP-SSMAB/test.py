from scipy.stats import bernoulli
avg = 0
for j in range(100):
    size = 10000
    x = bernoulli(0.3)
    x = x.rvs(size)
    sum = 0
    for i in x:
        sum += i

    # print(sum/size)
    avg += sum/size
print(avg/100)

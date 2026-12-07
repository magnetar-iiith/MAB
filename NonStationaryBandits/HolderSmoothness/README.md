# Empirical Evalution Code


Run simulation

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python mdbe_hidden_tent_experiment.py ^
  --betas 0.5,1.0,1.5,2.5 ^
  --horizons 2000,4000,8000,16000,32000,64000 ^
  --runs 10 ^
  --workers 20
```

Check the results in:

```
results_hidden_tent/mdbe_hidden_tent_final_regret.pdf
results_hidden_tent/mdbe_hidden_tent_cumulative_regret.pdf
```

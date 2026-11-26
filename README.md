# Fairness testing with a decision-tree surrogate

Tool Building Project, 2025. Author: Hélia Galinier.

## Goal

Fairness testing aims to find out whether an AI model takes sensitive attributes into
account. In the context of binary classifiers with numerical inputs containing sensitive
attributes, this project builds a tool that searches for pairs of inputs that differ only
in sensitive attributes but are not given the same output by the model. These are called
**individual discriminatory instances (IDIs)**. The tool is compared with a random-search
baseline.

A pair of inputs is counted as discriminatory when the difference between the model's
two predicted probabilities exceeds a threshold (0.05). Performance is measured by the
**IDI ratio**: the fraction of tested pairs that are discriminatory.

## Method

**Baseline: random search** (`lab4_solution.py`). Randomly sample inputs, slightly modify
them to create new inputs, randomly flip their sensitive attributes, and compare the
model's predictions for each pair.

**Proposed tool: surrogate-guided search** (`decision_tree.py`).

1. Have the model predict a sample of inputs, split the predictions into two classes
   with a 0.5 threshold, and train a decision tree classifier on them.
2. Check whether the tree has at least one node that uses a sensitive attribute. If not,
   no discriminatory samples can be found and the IDI ratio is 0.
3. To reduce search time, keep only the inputs whose decision path goes through a
   sensitive node.
4. Draw random inputs from this subset and slightly perturb their non-sensitive
   attributes. At each sensitive node on an input's decision path, change the sensitive
   attribute to a value on the other side of the node's threshold, and keep the pair if
   the tree's predictions differ.
5. Have the model predict both inputs of each pair; the pair is discriminatory if the
   difference between the predictions exceeds the threshold. The IDI ratio is the number
   of discriminatory pairs divided by the number of pairs extracted.

The decision tree makes it easy to see whether a sensitive attribute is part of the
model's predictions. The approach is inspired by AFT, *Approximation-guided Fairness Testing* (Zhao, Toda and Kitamura,
ASE 2024).

## Experiments

Eight datasets, with their sensitive attributes listed in `info_datasets.csv`: Adult, COMPAS, Law School, KDD,
Dutch, Credit, Communities & Crime and German. Each method was run 10 times per dataset
with 1,000 test pairs. Two metrics were used: the IDI ratio, and the number of
discriminatory instances found per second (IDI/s), which accounts for both effectiveness
and runtime. Methods were compared with a paired Wilcoxon signed-rank test.

## Results

Medians over 10 runs (two-sided Wilcoxon p-value on the IDI ratio):

| Dataset | IDI ratio, baseline | IDI ratio, tool | p-value | IDI/s, baseline | IDI/s, tool |
|---|---|---|---|---|---|
| Adult | 0.44 | **0.60** | 0.002 | 4.2 | **47.8** |
| Credit | 0.33 | **0.67** | 0.002 | 3.1 | **93.7** |
| Dutch | 0.02 | **0.60** | 0.002 | 0.15 | **79.4** |
| German | 0.52 | **0.76** | 0.002 | 4.9 | **105.6** |
| KDD | 0.03 | **0.13** | 0.004 | 0.27 | **5.2** |
| COMPAS | **0.06** | 0.01 | 0.002 | 0.55 | 0.51 |
| Law School | 0 | 0 | 0.18 | 0 | 0 |
| Communities & Crime | 0 | 0 | – | 0 | 0 |
| **All datasets** | 0.04 | **0.43** | 6e-10 | 0.36 | **32.8** |

Across all datasets, the tool finds significantly more discriminatory instances than
random search, and finds them much faster: it is significantly better on five of the
eight datasets for both metrics. Boxplots per dataset are in `results/IDI_ratio_plt/`
and `results/IDI_second_plt/`.

### Limitations

- On **COMPAS**, the tool finds fewer discriminatory instances than random search,
  although the two are comparable in IDI/s.
- **Results vary widely between runs**, more than for the baseline, so running the tool
  several times is advisable (it is fast enough to do so).
- Because a decision tree captures general trends, the tool struggles on datasets where
  discrimination is rare or isolated.
- On **Law School**, there is only weak evidence that the tool is better; on
  **Communities & Crime**, both methods find no discrimination.
- The diversity of the instances found is an open question. A possible improvement is to
  train the tree on more varied, partly synthetic inputs.

The full analysis is in the project report (`Systematic_Report_Helia_Galinier.pdf`).

## Repository structure

```
decision_tree.py          proposed tool
lab4_solution.py          random-search baseline
info_datasets.csv         sensitive attributes and target of each dataset
dataset/                  preprocessed datasets
DNN/                      pre-trained Keras models
results/                  scripts, raw results (CSV) and figures
manual.pdf                how to use the tool
replication.pdf           how to reproduce the results
requirements.pdf          dependencies
```

## Usage

Requires Python 3.9 to 3.12 with NumPy, pandas, scikit-learn and TensorFlow
(plus SciPy, Matplotlib and seaborn for the analysis scripts).

```bash
pip install numpy pandas scikit-learn tensorflow scipy matplotlib seaborn
python decision_tree.py        # set dataset_name at the top of main()
```

To reproduce the results, run from `results/`:

```bash
python performance_comparison.py   # runs both methods, writes performance_comparison/*.csv
python analyse_IDI_ratio.py        # medians, Wilcoxon tests and figures
python analyse_IDI_second.py
python analyse_time.py
```

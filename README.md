# Fairness testing of neural networks with a decision-tree surrogate

Course project, University of Birmingham (School of Computer Science), 2025.
Author: Hélia Galinier.

## Goal

A classifier shows **individual discrimination** when two inputs that differ only in a
sensitive attribute (e.g. sex, race, age) receive different predictions. This project
builds a tool that searches for such **individual discriminatory instances (IDIs)** in
pre-trained deep neural networks, and compares it with a random-search baseline.

A pair of inputs is counted as discriminatory when the difference between the model's
two predicted probabilities exceeds a threshold (0.05). Performance is measured by the
**IDI ratio**: the fraction of tested pairs that are discriminatory.

## Method

**Baseline: random search** (`lab4_solution.py`). Draw a test input, replace its
sensitive attributes with random values taken from the data, apply the same small
perturbation to the other attributes of both inputs, and compare the model's predictions.

**Proposed tool: surrogate-guided search** (`decision_tree.py`).

1. Query the neural network on a sample of inputs and train a decision tree to mimic
   its predictions.
2. Check whether the tree splits on any sensitive attribute. If it does not, the search
   stops (no discriminatory region is identified).
3. Keep only the inputs whose decision path goes through a sensitive node.
4. For each such input, change the sensitive attribute to a value on the other side of
   the node's threshold, and keep the pair if the tree's predictions differ.
5. Evaluate the candidate pairs on the original neural network and compute the IDI ratio.

The idea is to use the tree as a cheap, interpretable model of the network, so that the
search focuses on regions where sensitive attributes are likely to matter. The approach
is inspired by AFT, *Approximation-guided Fairness Testing* (Zhao, Toda and Kitamura,
ASE 2024).

## Experiments

Eight tabular fairness benchmarks, each with a pre-trained network (`DNN/`) and its
sensitive attributes listed in `info_datasets.csv`: Adult, COMPAS, Law School, KDD,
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
| Dutch | 0.02 | **0.60** | 0.002 | 0.2 | **79.4** |
| German | 0.52 | **0.76** | 0.002 | 4.9 | **105.6** |
| KDD | 0.03 | **0.13** | 0.004 | 0.3 | **5.2** |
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
- On **Law School** and **Communities & Crime**, neither method finds discrimination: the
  surrogate tree uses no sensitive attribute, so the tool stops immediately and its
  runtime there is not meaningful.
- The runtime comparison partly reflects implementation: the baseline queries the network
  one pair at a time, while the tool queries it in batches.
- The tool draws continuous values for sensitive attributes, which may produce inputs
  outside the data distribution (e.g. a non-binary value for a binary attribute).
- The diversity of the instances found was not assessed. A possible improvement is to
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

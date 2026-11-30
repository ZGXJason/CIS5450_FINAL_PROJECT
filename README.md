# E-Commerce Delivery Delay Risk Prediction

**CIS 5450: Big Data Analytics · Final Group Project · University of Pennsylvania**

Can an e-commerce platform identify late-delivery risks at payment approval, before shipment, when customer service can review only 10% of orders?

We develop and evaluate an order-level risk-ranking pipeline using the public Brazilian e-commerce dataset from Olist. Beyond predictive performance, we investigate temporal robustness, operational capacity, and whether flagged orders remain eligible for pre-shipment intervention.

## Start here

- [Final annotated notebook (V4)](notebooks/CIS5450_Final_Project_V4.ipynb) — authoritative research results and complete executable workflow.
- [Difficulty Topics notebook](notebooks/CIS_5450_Project_Difficulty_Topics_Completed.ipynb) — implementation, rationale, results, and code locations for three advanced concepts.
- [Presentation slides (PDF)](presentation/CIS5450_Final_Presentation.pdf) · [PowerPoint](presentation/CIS5450_Final_Presentation.pptx)
- [Interactive visualization library](presentation/CIS5450_Interactive_Visualization_Library.html) — download and open in a browser; no server required.
- [Environment requirements](requirements.txt)

## Dataset and prediction task

Source: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

| Source table | Role |
| --- | --- |
| `olist_orders_dataset.csv` | Order timestamps, delivery status, promised and actual delivery dates |
| `olist_order_items_dataset.csv` | Item prices, freight costs, and seller identifiers |
| `olist_customers_dataset.csv` | Customer geography |

The relational pipeline aggregates item records to the order level and joins customer information. After cleaning and eligibility filtering, the dataset contains **95,104 orders**, 22 columns, and a **6.84% late-delivery rate**. The target is delivery after the promised calendar date. The prediction point is payment approval; current-order shipment and actual delivery information are not model inputs.

![Relational data architecture](images/er_diagram.svg)

## Research workflow

1. **Data preparation:** validate records, aggregate items, join tables, define the target and eligible cohort.
2. **Exploratory analysis:** examine imbalance, delivery promises, shipping costs, order complexity, and geography.
3. **Statistical inference:** investigate order complexity and freight-cost associations using permutation tests, exact tests, bootstrap intervals, Holm adjustment, and stratified robustness checks.
4. **Feature engineering:** construct static features and 28 point-in-time historical signals, including smoothed risk estimates and sequential updates based on observable outcomes.
5. **Model development:** compare an interpretable logistic baseline, CatBoost, and chronological out-of-fold stacking; perform validation tuning, ablation, and imbalance diagnostics.
6. **Evaluation:** assess future-order performance, paired week-block uncertainty, subgroup errors, distribution shifts, review policies, and pre-shipment feasibility.
7. **Discussion:** interpret findings, limitations, and implications for a prospective customer-service pilot.

## Results

### Predictive performance

The primary metric is **Recall@Top10%**: the fraction of all late orders captured in the approximately 10% highest-risk review shortlist. Average precision (AP) and ROC-AUC supplement the ranking evaluation. The temporal test cohort contains 14,266 orders, including 616 late deliveries; each global shortlist contains 1,427 orders.

| Model | Validation recall | Test recall | Test precision | Test AP | ROC-AUC | Late orders found |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 33.86% | 18.34% | 7.92% | 0.078 | 0.645 | 113 |
| CatBoost | 34.33% | 21.92% | 9.46% | 0.084 | 0.646 | 135 |
| Stacking ensemble | 35.75% | 22.24% | 9.60% | 0.084 | 0.649 | 137 |

Stacking captures approximately 2.22 times the expected number of late orders under uniform random selection, at the same review workload. However, it identifies only two more delays than CatBoost; paired week-block bootstrap intervals for the model differences include zero. The observed ranking does not establish statistically reliable superiority or a production winner.

### Operational feasibility

| Stacking review policy | Orders reviewed | Late orders identified | Late and still unshipped at batch close |
| --- | ---: | ---: | ---: |
| Daily | 1,427 | 122 | 95 |
| Weekly | 1,427 | 127 | 69 |

Weekly review identifies more late orders, but daily review preserves **26 additional potential pre-shipment intervention opportunities** at equal total workload. The same qualitative trade-off holds across all three models. These are retrospective opportunities for review, not demonstrated prevented delays.

### Additional findings

- Multi-seller orders show a lower observed late-delivery rate (difference: −5.87 percentage points); higher-freight orders show a higher observed rate (+2.18 percentage points). These are associations, not causal effects.
- The CatBoost feature-bundle ablation improves validation recall from approximately 29.0% with basic features to 34.3% with sequential history; the benefit is not consistent on the test-period history sensitivity check.
- Median promised delivery time falls from 24 days in validation to 18 days in test. Distribution shift and weaker future-order performance motivate further prospective validation.

All numerical results above refer to the unified V4 execution, not earlier saved modeling outputs.

## Repository layout

```text
CIS5450_FINAL_PROJECT/
├── data/
│   ├── raw/
│   │   ├── olist_orders_dataset.csv
│   │   ├── olist_order_items_dataset.csv
│   │   └── olist_customers_dataset.csv
│   └── processed/
│       └── olist_cleaned.csv
├── experiments/                         # Exploratory experiments, if retained
├── images/
│   └── er_diagram.svg
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_hypothesis_testing.ipynb
│   ├── 04_modeling.ipynb
│   ├── CIS5450_Final_Project_V4.ipynb
│   └── CIS_5450_Project_Difficulty_Topics_Completed.ipynb
├── presentation/
│   ├── CIS5450_Final_Presentation.pptx
│   ├── CIS5450_Final_Presentation.pdf
│   ├── CIS5450_Presentation_Static.pptx
│   ├── CIS5450_Interactive_Visualization_Library.html
│   └── CIS5450_English_Recording_Script.md
├── requirements.txt
└── README.md
```

The four original notebooks document development history. Use V4 for the integrated analysis and final reported results. Optional backup and experiment files are omitted from this tree.

## Reproduce the analysis

### 1. Clone the repository

```bash
git clone https://github.com/ZGXJason/CIS5450_FINAL_PROJECT.git
cd CIS5450_FINAL_PROJECT
```

If the raw CSVs are not present, obtain the three listed tables from the dataset source and place them in `data/raw/`.

### 2. Create an isolated Python environment

The reference V4 execution used **Python 3.13.5**. The `requirements.txt` file pins the direct notebook and execution-related dependencies for reproducibility.

#### Option A: Conda (Recommended)

```bash
conda create -n cis5450_v4 python=3.13.5 -y
conda activate cis5450_v4
python -m pip install -r requirements.txt
python -m ipykernel install --user --name cis5450_v4 --display-name "CIS5450 V4"
```

In VS Code:

1. Install the Python and Jupyter extensions.
2. Open `notebooks/CIS5450_Final_Project_V4.ipynb`.
3. Click the kernel selector in the upper-right corner.
4. Select **CIS5450 V4**.
5. Restart the kernel and run all cells.

If the new kernel is not visible, refresh the kernel list or reload the VS Code window.

#### Option B: Python venv (macOS / Linux)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Select the `.venv` Python environment as the notebook kernel in VS Code.

For a browser-based notebook interface, optionally install JupyterLab (`python -m pip install jupyterlab`).

#### Verify the environment

```bash
python --version
python -m pip check
```

The recommended Python version is **3.13.5**. Exact numerical replication across different operating systems and hardware is not guaranteed.

### 3. Run the final notebook

Open `notebooks/CIS5450_Final_Project_V4.ipynb` from the repository root or the `notebooks/` directory. Restart the kernel and run all cells. The notebook rebuilds `data/processed/olist_cleaned.csv` from the raw CSVs, prints environment and input checksums, and performs final output consistency assertions. No separate execution of the four development notebooks is required.

The reference V4 run completed all 96 code cells in a fresh kernel with zero saved execution errors (approximately four minutes in the reference environment; runtime varies). The notebook records Python and package versions. Earlier modeling outputs were produced using different versions of CatBoost and scikit-learn; V4 preserves the original model configurations, reruns the candidate searches as diagnostics, and reports the unified current results. Exact numerical replication across platforms is not guaranteed.

## Scope and limitations

- The cohort consists of eventual deliveries meeting timing and data-validity criteria; it does not represent all approved orders.
- Full-cohort exploratory analysis and hypothesis testing include the later test period. Some validation labels were not mature at the test boundary. This is retrospective evaluation, not a pristine prospective holdout.
- Model scores are used for ranking; probability calibration has not been established.
- Batch quotas and batch sizes are evaluated retrospectively. Global ranking is a benchmark rather than a real-time policy.
- Identifying risks does not prove that customer-service outreach prevents delivery delays. A prospective pilot with predeclared review capacity and label-maturity cutoffs is needed to measure actual benefits and costs.

## Team

Gexiang Zhang · Ziyi Zhai · Yimeng Yin · Ziqi Shang

## Acknowledgments

Developed for CIS 5450: Big Data Analytics at the University of Pennsylvania. We acknowledge Olist for providing the public dataset. Dataset use remains subject to the terms of the original source; this README does not grant a new data license.

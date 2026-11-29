# Credit Card Customer Segmentation for Marketing Optimization

## 1. Project Overview & Business Objective
This project analyzes 6 months of credit card activity across **8,500 customers** (18 features) to uncover distinct behavioral segments and translate them into actionable, segment-specific marketing and credit-risk strategies.

Rather than relying on uniform, one-size-fits-all promotions, unsupervised machine learning is used to group cardholders by spending habits, repayment discipline, credit utilization, and cash-advance reliance.

---

## 2. Repository Structure
```text
├── README.md                                  # End-to-end project report & documentation
├── Credit_Card_Customer_Segmentation.ipynb    # Full EDA, preprocessing, clustering & profiling notebook
├── Project1_dataset.xlsx                      # Input dataset (8,500 customers x 18 features)
├── customer_segments_output.csv               # Final customer-to-segment assignments & KPIs
├── requirements.txt                           # Python dependencies for reproducibility
└── presentation/                              # 10-minute presentation slides (3 Dec 2026)
```

---

## 3. Dataset Description & Key Exploratory Findings (Step 1)
Each row represents one credit card holder over a 6-month observation period:

* **Dataset Shape:** `8,500` customers × `18` variables (`customer_id` + 17 behavioral/financial features).
* **Missing Values:**
  * `min_payments`: **298 missing values (`3.51%`)**. Exploratory checks revealed these rows correspond to near-zero balances (median `$18.90` vs. `$914.47` for non-missing rows) and zero median payments (`$0.00` vs. `$891.94`).
  * `credit_limit`: **1 missing value (`0.01%`)**.
* **Distributional Skewness & Outliers:** Monetary and transaction count variables (`purchases_amount`, `paid_advance`, `full_purchases`, `installments`, `payments`, `min_payments`, `nr_purchases`, `nr_cash_advances`) exhibit heavy right-skewness and high kurtosis—driven by a small tail of high-spending VIP customers alongside many low-activity accounts.
* **Schema Verification:** Although `paid_advance` is described in the brief alongside `nr_cash_advances`, exploratory inspection confirmed `paid_advance` captures continuous cash-advance amounts while `nr_cash_advances` records integer transaction counts.

---

## 4. Data Preprocessing & Feature Engineering (Steps 2 & 3)

### Preprocessing Pipeline
1. **Identifier Exclusion:** `customer_id` was removed prior to clustering to prevent artificial distance distortion and re-attached during segment profiling and export.
2. **Missing Value Imputation:** Applied **median imputation** to `credit_limit` and `min_payments` to remain robust against skewed distributions.
3. **Log Transformation (`np.log1p`):** Applied `log1p(clip(lower=0))` to all heavily right-skewed monetary, count, and ratio features to compress extreme tails while preserving zero values.
4. **Robust Scaling (`RobustScaler`):** Centered features using the median and scaled by the interquartile range (IQR), preventing high-value tail outliers from dominating Euclidean distances.

### Domain Feature Engineering
Five behavioral ratios were engineered using safe zero-denominator handling (`np.where(denom > 0, num / denom, 0.0)`) to capture financial intent beyond raw totals:

| Engineered Feature | Formula | Behavioral Signal Captured |
| :--- | :--- | :--- |
| `credit_utilization` | `balance_account / credit_limit` | Share of available credit line actively used |
| `avg_purchase_value` | `purchases_amount / nr_purchases` | Average ticket size per retail purchase |
| `avg_cash_advance` | `paid_advance / nr_cash_advances` | Average cash withdrawal size per advance |
| `payment_to_min_ratio` | `payments / min_payments` | Extent to which payments exceed minimum dues |
| `installment_share` | `installments / purchases_amount` | Preference for installment plans vs. one-off purchases |

---

## 5. Clustering Methodology & Model Selection (Step 4)
**K-Means** clustering (`n_init=20`, `random_state=42`) was evaluated across $k \in [2, 8]$ on the 22-feature `log1p` + `RobustScaler` matrix:

| $k$ | Inertia | Silhouette Score | Davies–Bouldin Index | Calinski–Harabasz Index |
| :---: | :---: | :---: | :---: | :---: |
| 2 | 125,355 | 0.3025 | 1.7061 | 3,053.6 |
| 3 | 99,708 | **0.3387** | 1.2356 | 2,953.5 |
| **4** | **81,354** | **0.2835** | **1.2229** | **2,795.3** |
| 5 | 72,566 | 0.2932 | 1.1476 | 2,520.9 |
| 6 | 66,851 | 0.2512 | 1.3638 | 2,315.4 |

### Why $k = 4$ Was Selected
* **Business Granularity vs. Metric Separation:** While $k = 3$ achieves the highest raw Silhouette score (`0.3387`), it merges distinct repayment behaviors. Choosing **$k = 4$** sits right at the Inertia elbow (`81,354`), improves Davies–Bouldin (`1.2229`), and cleanly separates **full-paying transactors** from **revolving purchase spenders**, **cash-advance revolvers**, and **dormant/light users**.
* **Algorithm Comparison:** K-Means ($k = 4$, Silhouette `0.2835`) substantially outperformed a 4-component Gaussian Mixture Model (`0.1034`) on the scaled feature space.
* **Initialization Stability:** Adjusted Rand Index (ARI) across alternative random seeds (`0, 1, 7, 123, 999`) against seed `42` scored **0.9996–1.0000**, confirming highly stable cluster assignments.
* **2D PCA Projection:** The first two principal components explain **52.7%** of variance (`29.4%` PC1, `23.2%` PC2) and visually confirm clear separation across all four segments.

---

## 6. Customer Segment Profiles & Business Impact (Step 5)
Because financial variables are right-skewed, **segment medians** (in original unscaled units) are reported alongside total portfolio volume shares:

| Cluster & Persona | Customers (% Share) | Portfolio Purchase Share | Portfolio Cash-Advance Share | Ending Balance Share | Median Balance | Median Purchases | Median Cash Advance | Median Credit Limit | Full-Pay % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cluster 2: Revolving Purchase Spenders** | 4,342 (`51.1%`) | **68.0%** | 46.6% | **63.9%** | $1,201.41 | $671.68 | $0.00 | $3,500 | 0% |
| **Cluster 3: Cash-Advance Revolvers** | 1,818 (`21.4%`) | 0.1% | **46.5%** | 33.2% | $1,673.23 | $0.00 | $1,333.24 | $3,000 | 0% |
| **Cluster 0: Transactors / Full Payers** | 1,242 (`14.6%`) | 27.4% | 1.7% | 1.8% | $86.29 | $874.04 | $0.00 | $4,000 | **83%** |
| **Cluster 1: Dormant / Light Users** | 1,098 (`12.9%`) | 4.5% | 5.2% | 1.1% | $22.76 | $150.00 | $0.00 | $2,700 | 0% |

### Persona Takeaways
1. **Revolving Purchase Spenders (`51.1%`):** The core revenue engine—frequent buyers (median `12` purchases, `41%` credit utilization) who carry balances month-to-month (`0%` full-payment rate) and generate **68.0%** of total purchase volume.
2. **Cash-Advance Revolvers (`21.4%`):** Liquidity-constrained cardholders with virtually zero retail purchases (`$0` median), heavy cash-advance usage (median `4` advances totaling `$1,333.24`), and the highest ending balances (`$1,673.23`, `68%` utilization).
3. **Transactors / Full Payers (`14.6%`):** High-creditworthiness customers with the highest credit limits (`$4,000`), highest median spend (`$874.04`, heavily installment-assisted at `83%`), minimal ending balances (`$86.29`), and an `83%` full-payment rate.
4. **Dormant / Light Users (`12.9%`):** Minimal engagement (median `2` purchases, `$150` spend, `$22.76` balance) representing untapped activation potential and churn risk.

---

## 7. Actionable Marketing Recommendations (Step 6)

| Target Segment | Primary Objective | Recommended Marketing & Product Actions | Guardrails / KPIs |
| :--- | :--- | :--- | :--- |
| **Revolving Purchase Spenders** (`51.1%`) | Grow share-of-wallet & convert revolving balances into structured fee/interest revenue | • Offer **0% APR or low-fee Buy-Now-Pay-Later (BNPL)** installment conversions on large retail purchases.<br>• Launch tiered category cashback/points to keep the card top-of-wallet. | Monitor utilization creep (`>70%`) to avoid pushing healthy revolvers into delinquency. |
| **Cash-Advance Revolvers** (`21.4%`) | Mitigate credit/default risk & transition away from costly cash advances | • Offer **structured personal loan / balance-conversion** products with predictable monthly installments.<br>• Deploy automated payment-due reminders and financial wellness nudges; pause automatic credit-limit increases. | Track delinquency rates, payment-to-minimum ratio (`1.09` median), and cash-advance frequency reduction. |
| **Transactors / Full Payers** (`14.6%`) | Retain prime customers & expand interchange volume | • Provide **premium travel/lifestyle rewards**, merchant partner perks, and annual-fee waivers.<br>• Proactively offer **credit-limit increases** to capture larger discretionary spend. | Track retention rate, total purchase volume growth, and net interchange margin. |
| **Dormant / Light Users** (`12.9%`) | Reactivate card usage & prevent account attrition | • Run low-cost **spend-$X-get-$Y reactivation campaigns**.<br>• Incentivize setting up **recurring bill payments** (utilities, subscriptions) with small cashback credits. | Measure 60-day reactivation rate and campaign ROI before scaling incentives. |

---

## 8. Limitations & Next Steps
* **Static 6-Month Snapshot:** The dataset aggregates 6 months into static totals/frequencies without monthly time-series trajectories, preventing direct detection of seasonal spikes or early churn/delinquency trends.
* **Absence of Demographic & External Bureau Data:** Income, age, occupation, and external credit bureau scores are unavailable; marketing offers—especially credit-limit increases or loan conversions—must be gated by internal risk underwriting.
* **Spherical Cluster Assumption:** K-Means partitions space into convex Voronoi cells; future iterations could test behavioral sub-segmentation (e.g., splitting one-off luxury buyers from installment buyers within Cluster 2) and validate lift via controlled A/B campaign experiments.

---

## 9. How to Reproduce
1. Clone the repository and navigate to the project directory.
2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Ensure `Project1_dataset.xlsx` is in the root folder, then open and run all cells sequentially in `Credit_Card_Customer_Segmentation.ipynb` to reproduce all figures, metrics, and `customer_segments_output.csv`.
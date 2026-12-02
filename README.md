# 📦 Supply Chain Performance Analysis & Late Delivery Prediction

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-NumPy-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![SMOTE](https://img.shields.io/badge/Imbalanced--Learn-SMOTE-success)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-74%25-brightgreen)

An end-to-end supply chain analytics and machine learning project built on the **DataCo Supply Chain Dataset** (`180,519` records). This study investigates order fulfillment delays, profit leakage, operational bottlenecks, and temporal patterns across `172,765` completed orders, followed by a supervised **Random Forest Classifier** (with **SMOTE**) to flag orders at risk of late delivery before dispatch.

---

## 🏗️ End-to-End Pipeline

```mermaid
flowchart LR
    A[📂 DataCo Dataset<br/>180,519 Rows × 53 Cols] --> B[🧹 Data Cleaning<br/>Drop 33 Redundant Cols &<br/>Remove Canceled Orders → 172,765]
    B --> C[⚙️ Feature Engineering<br/>Order Processing Time, Delay Days,<br/>Profitability & Time Features]
    C --> D[📊 EDA & Root Cause<br/>KPIs, Bottlenecks, Regional<br/>Drivers & Temporal Trends]
    D --> E[⚖️ Preprocessing & SMOTE<br/>Frequency Encoding &<br/>Class Balancing]
    E --> F[🌲 Random Forest Model<br/>74% Accuracy · 0.78 Late Precision<br/>0.75 Late Recall]
```

---

## 📊 Executive KPIs & Financial Baseline

After removing `7,754` canceled shipments (`Shipping canceled`) and dropping `33` redundant, PII, or null columns, `172,765` active orders were analyzed across 20 core variables:

| Metric | Value | Operational Takeaway |
| :--- | :---: | :--- |
| **Total Active Orders** | **172,765** | Filtered from 180,519 raw records (0 duplicates) |
| **Late Deliveries** | **94,523 (54.71%)** | Over half of all orders miss their scheduled delivery window |
| **On-Time Deliveries** | **78,242 (45.29%)** | Includes early (`-2` to `-1` days) and exact on-time (`0` days) orders |
| **Total Profit (Profitable Orders)** | **$7.5M** | 80.7% of orders are profitable; 18.7% are loss-making; 0.6% break-even |
| **Profit at Risk (Delayed Orders)** | **$2.1M** | Driven by high delay volume rather than per-order margin collapse |
| **90th Percentile Delay** | **3.00 Days** | Most delays fall between 1 and 3 days (`31.0%` arrive exactly 1 day late) |
| **Average Order Profit** | **$22.03** | Mean profit stays relatively steady ($20.03–$23.36) across delay cohorts |

---

## 🔍 Key Analytical Insights

### 1. Bottleneck Detection Across 6 Operational Dimensions
- **Shipping Mode is the Primary Driver:** `First Class` experiences a **100.0%** delay rate and `Second Class` hits **79.8%**, compared to **39.8%** for `Standard Class` and **0.0%** for `Same Day`.
- **Systemic Regional Spread:** Delay rates cluster tightly between **55.1%** (East of USA) and **58.7%** (Central Africa), pointing to network-wide fulfillment issues rather than a single isolated market.
- **Uniform Customer Segment Impact:** `Home Office` (**55.4%**), `Consumer` (**54.6%**), and `Corporate` (**54.5%**) face nearly identical delay rates.
- **Department & Order Status Friction:** `Health and Beauty` (**56.9%**) and `Pet Shop` (**56.6%**) lead department delays, while orders in `PENDING` (**55.3%**) and `PAYMENT_REVIEW` (**55.3%**) show elevated lateness.

### 2. Deep-Dive Root Cause Analysis (Central Africa — 58.7% Delay Rate)
Drilling into the highest-delay region revealed the top contributing operational factors:
1. `Shipping Mode: First Class` (**100.0%** delayed) & `Second Class` (**82.8%** delayed)
2. `Order Status: PAYMENT_REVIEW` (**80.0%** delayed) & `PENDING` (**69.1%** delayed)
3. `Payment Type: PAYMENT` (**63.6%**) & `TRANSFER` (**63.3%**)
4. `Departments: Outdoors` (**61.3%**) & `Golf` (**60.8%**)

### 3. Temporal Delay Patterns
- **Monthly Peaks:** Highest delay rates occur in **August (55.4%)**, **September (55.4%)**, and **December (55.2%)**, reflecting seasonal surge pressure.
- **Day-of-Week Stability:** Minimal variance across the week (**55.5%** on Monday to **55.2%** on Sunday).
- **Intra-Day Spikes:** Peak delay rates appear around **20:00 / Hour 21 (57.1%)**, **11:00–12:00 (56.7%)**, and **14:00 (56.0%)**.

---

## 🤖 Predictive Modelling (`Late_delivery_risk`)

To proactively flag high-risk orders prior to dispatch, a supervised classification pipeline was implemented:

- **Feature Engineering:** Created `Order Processing Time` (`shipping date - order date`), `Delay` (`Order Processing Time - Days for shipment (scheduled)`), `Is_Delayed`, `Profitability Flag`, and temporal features (`order_month`, `order_day`, `order_hour`).
- **Encoding & Splitting:** Applied frequency encoding to categorical features and performed a stratified train/test split (`80/20`, leaving `34,553` unseen test records).
- **Class Balancing (SMOTE):** Balanced the training set from `59,030` On-Time / `79,182` Late orders to `79,182` / `79,182` using **SMOTE**.
- **Model:** Trained a **Random Forest Classifier** (`scikit-learn`).

### Test Set Evaluation (`34,553` Records)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Class 0 (On-Time)** | 0.68 | 0.72 | 0.70 | 14,758 |
| **Class 1 (Late Delivery)** | **0.78** | **0.75** | **0.77** | 19,795 |
| **Overall / Weighted Avg** | **0.74** | **0.74** | **0.74** | **34,553** |

> **Model Takeaway:** When the model flags an order as a late-delivery risk, it is right **78% of the time** while capturing **75% of all actual late deliveries** enabling targeted logistics intervention before dispatch.

---

## 💡 Strategic Recommendations

1. **Audit First & Second Class SLAs:** Re-evaluate carrier commitments and scheduled shipping windows for `First Class` (100% late) and `Second Class` (79.8% late) tiers.
2. **Deploy Pre-Dispatch Risk Alerts:** Integrate the Random Forest classifier into the order management pipeline to trigger priority routing for flagged orders.
3. **Automate Payment Review Escalations:** Reduce hold times on `PAYMENT_REVIEW` and `PENDING_PAYMENT` orders that bottleneck warehouse release.
4. **Seasonal Capacity Planning:** Pre-position inventory and expand carrier capacity ahead of **August–September** and **December** volume surges.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `train_test_split`, `classification_report`), Imbalanced-learn (`SMOTE`)
- **Environment:** Google Colab / Jupyter Notebook

---

## 📁 Repository Structure

```text
supply-chain-performance-analysis/
├── DescriptionDataCoSupplyChain.csv         # Data dictionary & field descriptions (53 variables)
├── Supply_Chain_Complete_Analysis.ipynb     # End-to-end cleaning, EDA, visualizations & RF model
├── Supply_Chain_Performance_ReportAA.pdf    # Executive report with charts, KPIs & recommendations
└── README.md                                # Project documentation
```

*(Note: Due to GitHub's file size limits, the 91.5 MB raw dataset `DataCoSupplyChainDataset.csv` is hosted in [GitHub Releases](https://github.com/vishaltilokani/supply-chain-performance-analysis/releases).)*

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/vishaltilokani/supply-chain-performance-analysis.git](https://github.com/vishaltilokani/supply-chain-performance-analysis.git)
   cd supply-chain-performance-analysis
   ```

2. **Download the Dataset:**
   - Download `DataCoSupplyChainDataset.csv` (`180,519` rows × `53` columns) from the [GitHub Releases (`v1.0`)](https://github.com/vishaltilokani/supply-chain-performance-analysis/releases/tag/v1.0) page and place it in the project root directory.

3. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter
   ```

4. **Run the analysis:**
   - Open `Supply_Chain_Complete_Analysis.ipynb` in Jupyter Notebook or Google Colab and run all cells (the dataset is loaded with `encoding="latin-1"`).

---

## 👤 Author

**Vishal Tilokani**  
- GitHub: [@vishaltilokani](https://github.com/vishaltilokani)  
- LinkedIn: [Vishal Tilokani](https://www.linkedin.com/in/vishal-tilokani-55b934282/)

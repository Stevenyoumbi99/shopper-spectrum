# Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

## Problem statement

An online retailer wants to understand its customers and increase sales. This project:

1. **Segments customers** by purchasing behaviour (Recency, Frequency, Monetary) so marketing can target each group differently.
2. **Recommends similar products** based on what customers buy together.

Both models are served in an interactive Streamlit app.

## Dataset

`online_retail.csv`: transactions from an online retailer.

- **541,909 rows × 8 columns**
- Period: **2022-12-01 to 2023-12-09**
- Columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`

## Approach

1. **Data cleaning**: remove rows with missing `CustomerID`, cancelled invoices (`InvoiceNo` starting with "C"), rows with `Quantity` ≤ 0 or `UnitPrice` ≤ 0, duplicate rows and non-product stock codes (postage, fees, manual adjustments). Then fix data types and add `TotalPrice = Quantity × UnitPrice`.
2. **Exploratory data analysis**: transactions by country, best-selling products, monthly revenue, spend per transaction and per customer.
3. **RFM feature engineering**: compute Recency (days since last purchase), Frequency (number of invoices) and Monetary (total spend) for each customer.
4. **Scaling**: apply `log1p` to reduce skew, then `StandardScaler`.
5. **Clustering**: KMeans with **k = 4**, chosen with the elbow method and silhouette score. Clusters are labelled from their average R, F and M values.
6. **Product recommendations**: item-based collaborative filtering. Build a customer × product purchase matrix (bought / not bought), compute cosine similarity between products and return the 5 most similar products.

## Key results

- Cleaned data: **391,150 rows**, **4,334 customers**, **3,860 products** (unique names after trimming whitespace)
- KMeans (k = 4) silhouette score: **0.337**

| Segment | Customers | Avg Recency (days) | Avg Frequency | Avg Monetary |
|---|---|---|---|---|
| High-Value | 679 | 10.4 | 14.0 | 8,209.7 |
| Regular | 1,199 | 67.2 | 4.2 | 1,801.9 |
| Occasional | 808 | 16.9 | 2.1 | 536.5 |
| At-Risk | 1,648 | 179.7 | 1.3 | 345.1 |

Example recommendation for **GREEN VINTAGE SPOT BEAKER**: PINK VINTAGE SPOT BEAKER (0.716), RED VINTAGE SPOT BEAKER (0.697), BLUE VINTAGE SPOT BEAKER (0.692), PINK POLKADOT CUP (0.261), RED RETROSPOT CUP (0.260).

## Streamlit app features

- **Home**: project overview.
- **Clustering**: enter Recency, Frequency and Monetary values to predict the customer's segment, with a suggested marketing action.
- **Recommendation**: enter a product name (exact or partial match) to get the 5 most similar products with their similarity scores.

## Folder structure

```
.
├── Shopper_Spectrum.ipynb          # Analysis notebook: cleaning, EDA, RFM, clustering, recommendations
├── app.py                          # Streamlit app
├── online_retail.csv               # Dataset
├── models/
│   ├── rfm_scaler.pkl              # StandardScaler fitted on log1p(RFM)
│   ├── kmeans_model.pkl            # KMeans model (k = 4)
│   ├── cluster_labels.pkl          # Cluster number → segment name
│   └── product_recommendations.pkl # Top-5 similar products for each product
├── requirements.txt
└── README.md
```

## How to run

1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `Shopper_Spectrum.ipynb` to view the analysis. Running all cells regenerates the files in `models/`.
3. Start the Streamlit app:
   ```bash
   python -m streamlit run app.py
   ```

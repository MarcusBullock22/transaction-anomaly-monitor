# Transaction Anomaly Monitor

[Open the Streamlit dashboard](https://transaction-anomaly-monitor.streamlit.app/)

How much review work does a detector create? This app fits an Isolation Forest to 500 synthetic transactions and scores a combined set containing 10 deliberately unusual records. Compare flagged rows with the known labels to see which records a reviewer would inspect.

## Run locally

Use a virtual environment and run these commands at the repository root.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Input schema and interpretation

The CSV importer expects numeric columns named `quantity`, `unit_price`, `discount_percent` and `days_to_ship`. The model uses a fixed random seed and a contamination parameter of 0.02.

The built-in example reuses the ordinary training rows for scoring. Its metrics demonstrate the review workflow and should not be interpreted as an independent estimate of production accuracy. A flagged transaction calls for investigation, especially when uploaded data follows a different distribution.

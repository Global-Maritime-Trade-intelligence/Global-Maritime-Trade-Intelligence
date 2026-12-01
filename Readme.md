# Global Maritime Trade Intelligence

Streamlit dashboard and models built on the cleaned datasets in `Datasets/processed`
(UNCTAD seaborne trade, container throughput, merchant fleet and LSCI; World Bank CPPI; IMF PortWatch chokepoints).
The analysis behind it is in the `Capstone*.ipynb` notebooks.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dashboard sections

- **Overview**: headline numbers, seaborne trade by cargo, container throughput, busiest chokepoints.
- **Trade flows**: seaborne trade by region, cargo and flow, with forecasts to 2030.
- **Ports & routes**: CPPI rankings, port history, and port types from K-Means clustering.
- **Chokepoints**: daily traffic, Red Sea disruption comparison, anomaly detection.
- **Models**: container throughput regression with a "try it" predictor.

## Models (`models/`)

| Module | What it does |
| --- | --- |
| `data.py` | Loaders for the cleaned CSVs |
| `regression.py` | Predicts country container throughput (TEU) from LSCI, fleet size, container share, year. Train 2010-2018, test 2019+ |
| `clustering.py` | K-Means port types from CPPI history and indices |
| `forecasting.py` | Naive, drift and damped-drift annual seaborne trade forecasts, best method per series by rolling-origin test |
| `anomalies.py` | Robust z-score (7-day average vs trailing 90-day median) for chokepoint traffic |

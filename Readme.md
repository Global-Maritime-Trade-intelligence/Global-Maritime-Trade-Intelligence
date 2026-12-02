# Global Maritime Trade Intelligence

Streamlit dashboard built on the cleaned datasets in `Datasets/processed`
(UNCTAD seaborne trade, container throughput, merchant fleet and LSCI; World Bank CPPI; IMF PortWatch ports and chokepoints).
The models are the ones in `Capstone_Modelling.ipynb`; the earlier analysis is in the `Capstone*.ipynb` notebooks.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first visit to the port groups, unusual months and key findings views reads the 79 MB PortWatch file,
so it takes a little while. Results are cached after that.

## Dashboard sections

- **Overview**: headline numbers, seaborne trade by cargo, container throughput, busiest chokepoints.
- **Trade flows**: seaborne trade by region, cargo and flow, plus the ARIMA forecast of world trade with the naive and drift baselines.
- **Ports & routes**: CPPI rankings and history, K-Means port groups, and Isolation Forest unusual months.
- **Chokepoints**: daily traffic, and disruption and recovery for Suez, Bab el-Mandeb, the Cape and Hormuz.
- **Models**: container throughput (regression and neural network against two baselines) with a "try it" estimator.
- **Key findings**: results written from the actual model outputs, and how to read them.

## Models (`models/`)

| Module | Notebook model | What it does |
| --- | --- | --- |
| `regression.py` | Model 1 | Linear regression of country container throughput (TEU) on container-ship port calls and LSCI. Raw or log form chosen on a validation year. Trained on earlier years, last two years held out |
| `neural_net.py` | Model 2 | Small neural network (scikit-learn `MLPRegressor`) on the same data, three layer layouts compared on the validation year |
| `forecasting.py` | Model 3 | ARIMA forecast of world dry cargo and total goods loaded, compared with naive and drift baselines |
| `clustering.py` | Model 4 | K-Means groups of ports from PortWatch 2025 daily calls and vessel type shares, K chosen by silhouette |
| `anomalies.py` | Model 5 | Isolation Forest on each port's monthly change against its previous 12 months |
| `disruptions.py` | Disruption and recovery | 30-day traffic against the previous 90 days, recovery at 90% for 30 days |
| `findings.py` | Final findings | Plain-language summary of the outputs |
| `data.py` | | Loaders for the cleaned files |

Results are exploratory. Small samples, short annual series and a previously inspected test period limit confidence.

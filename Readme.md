# Global Maritime Trade Intelligence

Streamlit dashboard built on the cleaned datasets in `Datasets/processed`
(UNCTAD seaborne trade, container throughput, merchant fleet, port calls and LSCI; World Bank CPPI; IMF PortWatch ports and chokepoints).
All the analysis, from cleaning through modelling and evaluation, is in `Capstone_Final.ipynb`.

## Summary

**Question.** How has global seaborne trade moved, what do connectivity and port activity have to do with it, how did major shocks affect it, and can it be forecast? The project follows CRISP-DM across eight datasets: UNCTAD seaborne trade, container throughput, merchant fleet, liner connectivity (LSCI) and port calls; World Bank CPPI; IMF PortWatch ports and chokepoints.

**What we found**
- **Trade keeps growing, with brief dips.** World loaded seaborne goods rose from about 6.3 to 12.1 billion tonnes between 2000 and 2024. The 2009 crisis cut it by about 10%, and COVID-19 by about 3%. Both recovered within 2 to 3 years.
- **Connectivity is the strongest link to container throughput.** A regression on LSCI explains about 85% of the differences between countries, including countries the model never saw. Fleet size and container share add almost nothing. This is an association, not a cause.
- **Ports fall into six types**, from major multi-purpose hubs such as Singapore, Shanghai and Rotterdam to small general-cargo ports. The groups are stable but overlap.
- **Shocks show up clearly in the routes.** Since late 2023, Suez Canal and Bab el-Mandeb traffic has run well below its 2023 level while the Cape of Good Hope has risen, which fits rerouting. Hormuz traffic collapsed in early 2026.
- **Forecasts are exploratory.** World trade is projected at about 13.5 billion tonnes by 2030 (interval roughly 12.6 to 14.4). Statistical models beat simply repeating last year only modestly, and they do worst in shock years.

**Limits.** Annual series have only 25 points, country-level port-call data covers 22 countries, and results show associations, not causes.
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

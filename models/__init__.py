"""Models for the Global Maritime Trade Intelligence dashboard.

These are the five models from Capstone_Modelling.ipynb (Sumeya's notebook), turned into
reusable code, plus the disruption and recovery analysis.

Modules
-------
data         loaders for the cleaned files in Datasets/processed
regression   Model 1: multiple linear regression for container throughput (TEU)
neural_net   Model 2: neural network (MLP) for container throughput
forecasting  Model 3: ARIMA forecasts of world seaborne trade
clustering   Model 4: K-Means port groups from PortWatch port calls
anomalies    Model 5: Isolation Forest on monthly port activity
disruptions  disruption and recovery at chokepoints
findings     plain-language summary of the model results
"""

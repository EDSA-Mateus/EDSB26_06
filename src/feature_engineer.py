import numpy as np
import pandas as pd

from src import feature_selection as fs
from src import unsupervised
from sklearn.preprocessing import MinMaxScaler

FEATURES_TO_DROP = [
    "ID",
    "Country",
    "State",
    "Churn Label",
    "Customer Status",
    "Churn Category",
    "Churn Reason",
    "Customer ID",
    "Lat Long",
    "Under 30",
    "Senior Citizen",
    "Dependents",
    "Referred a Friend",
    "City",
    "Longitude",
    "Latitude",
    "Churn Score",
    "Total Revenue",
    "CLTV",
    "Satisfaction Score",
]

BINARY_COLS = [
    # "Gender",
    "Married",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Paperless Billing",
    "automatic_payment",
    # "offer_acceptance_flag",
]

SERVICE_COLUMNS = [
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
]

CLUSTERS = {
    "financial_cluster": (
        ["Monthly Charge", "Total Charges", "extra_charges_ratio"],
        3,
    ),
    "services_cluster": (
        ["total_services", "Avg Monthly GB Download", "Tenure in Months"],
        3,
    ),
}

FINAL_FEATURES = [
    "contract_risk_score",
    "Monthly Charge",
    "Age",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly Long Distance Charges",
    "Number of Dependents",
    "data_usage_efficiency",
    "Total Long Distance Charges",
    "Payment Method_Credit Card",
    "Total Extra Data Charges",
    "Streaming Music",
    "Paperless Billing",
    "Online Backup",
    "Internet Type_Fiber Optic"
]


def preprocessing(df):
    """Clean the raw data: remove duplicates, fill missing values and keep non-Joined customers with more than 3 months of tenure."""
    df_preprocessed = df.copy()
    df_preprocessed = df_preprocessed.drop_duplicates()

    df_preprocessed["Offer"] = df_preprocessed["Offer"].fillna("No Offer")
    df_preprocessed["Internet Type"] = df_preprocessed["Internet Type"].fillna("No Internet Service")

    df_preprocessed.loc[df_preprocessed["Customer Status"] != 'Churned', "Churn Category"] = "Not applicable"
    df_preprocessed.loc[df_preprocessed["Customer Status"] != 'Churned', "Churn Reason"] = "Not applicable"
    df_preprocessed = df_preprocessed[df_preprocessed["Customer Status"] != "Joined"]
    df_preprocessed = df_preprocessed[df_preprocessed["Tenure in Months"] > 3 ]
    return df_preprocessed



def feature_engineer(df, saved=None, only_final=True, scale = True):
    """
    TRAIN: feature_engineer(X_train)
        -> learns (quartiles, clusters, encoder) and returns the df + the 'saved' dictionary
    TEST:  feature_engineer(X_test, saved)
        -> uses what was learned in training, learns nothing new
    """
    
    training = saved is None
    if training:
        saved = {}

    df = df.drop(columns=FEATURES_TO_DROP, errors="ignore")

    df["extra_charges_ratio"] = np.where(
        df["Total Charges"] == 0,
        0,
        (df["Total Extra Data Charges"] + df["Total Long Distance Charges"])
        / df["Total Charges"],
    )

    df["total_services"] = (
        df[SERVICE_COLUMNS].apply(lambda x: (x == "Yes").astype(int)).sum(axis=1)
    )

    df["data_usage_efficiency"] = np.where(
        df["Monthly Charge"] == 0,
        0,
        df["Avg Monthly GB Download"] / df["Monthly Charge"],
    )

    df["tenure_groups"] = pd.cut(
        df["Tenure in Months"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=["A", "B", "C", "D"],
        include_lowest=True,
    )

    contract_risk = {"Month-to-Month": 2, "One Year": 1, "Two Year": 0}
    df["contract_risk_score"] = df["Contract"].map(contract_risk)

    automatic_methods = ["Bank Withdrawal", "Credit Card"]
    df["automatic_payment"] = df["Payment Method"].isin(automatic_methods).astype(int)

    df["Paperless Billing"] = df["Paperless Billing"].map({"Yes": 1, "No": 0})

    df["historical_charge"] = np.where(
        df["Tenure in Months"] == 0, 0, df["Total Charges"] / df["Tenure in Months"]
    )

    df["referral_velocity"] = np.where(
        df["Tenure in Months"] == 0,
        0,
        df["Number of Referrals"] / df["Tenure in Months"],
    )

    df["tenure_charge_product"] = df["Tenure in Months"] * df["Monthly Charge"]
    df["offer_acceptance_flag"] = (~df["Offer"].isin(["No Offer", "None"]) & df["Offer"].notna()).astype(int)

    if training:
        _, saved["population_edges"] = pd.qcut(df["Population"], q=4, retbins=True)

    edges = saved["population_edges"].copy()
    edges[0] = -np.inf
    edges[-1] = np.inf 

    df["population_density_tier"] = pd.cut(
        df["Population"],
        bins=edges,
        labels=["Low", "Medium-Low", "Medium-High", "High"],
        include_lowest=True,
    )
    df = df.drop(columns=["Population", "Zip Code"], errors="ignore")


    exclude = ["Paperless Billing", "automatic_payment"]
    yes_no_cols = [c for c in BINARY_COLS if c not in exclude]
    df = fs.map_binaries(df, yes_no_cols)

    if training:
        saved["clusters"] = {}

    for name, (variables, n_clusters) in CLUSTERS.items():
        if training:
            saved["clusters"][name] = unsupervised.fit_clusters(
                df, variables, n_clusters
            )

        labels = unsupervised.predict_clusters(df, saved["clusters"][name])
        df[name] = pd.Series(labels, index=df.index).astype(object)

    if training:
        df_enc, saved["encoder"] = fs.encode_data(df, return_encoder=True)
    else:
        df_enc = fs.encode_data(df, encoder=saved["encoder"], fit_encoder=False)

    if training:
        saved["scaler"] = MinMaxScaler().fit(df_enc)
 
    if scale:
        df_enc = pd.DataFrame(
            saved["scaler"].transform(df_enc),
            columns=df_enc.columns,
            index=df_enc.index,
        )
 
    if only_final:
        df_enc = df_enc[FINAL_FEATURES]
 
    return df_enc, saved

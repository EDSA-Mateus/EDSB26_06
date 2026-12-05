import pandas as pd
import os
from pathlib import Path, PureWindowsPath

def get_dir_root():
    """Return the project root, whether running from the root or from notebooks/."""
    return Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

def import_data(excel_file, folder):  
    """Load an Excel or CSV file from data/<folder> into a DataFrame."""
    raw_path = get_dir_root() / "data" / folder
    file_path = raw_path / excel_file
    if not raw_path.exists():
        raise FileNotFoundError(f"Path not found: {file_path}")
    else:
        if file_path.suffix in [".xlsx", ".xls"]:
            return pd.read_excel(file_path, engine="openpyxl")
        elif file_path.suffix == ".csv":
            return pd.read_csv(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")


def telco_dataframe_merge():
    """Load the five raw Telco tables, merge them into one DataFrame and return it with the source tables."""
    df_demographics = import_data("Telco_customer_churn_demographics.xlsx", "raw")
    df_location = import_data("Telco_customer_churn_location.xlsx", "raw")
    df_population = import_data("Telco_customer_churn_population.xlsx", "raw")
    df_services = import_data("Telco_customer_churn_services.xlsx", "raw")
    df_status = import_data("Telco_customer_churn_status.xlsx", "raw")

    cols_to_drop = ['Count', 'Quarter']

    for df in [df_demographics, df_location, df_population, df_services, df_status]:
        df.drop(columns=cols_to_drop, errors='ignore', inplace=True)

    df_customer = df_services.merge(df_demographics, on='Customer ID', how='inner')\
        .merge(df_location, on='Customer ID', how='inner')\
        .merge(df_status, on='Customer ID', how='inner')

    df = df_customer.merge(df_population, on='Zip Code', how='left')

    return df, df_demographics, df_location, df_population, df_services, df_status

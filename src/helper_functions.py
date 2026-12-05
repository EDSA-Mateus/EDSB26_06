import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
try:
    from src import data_loader as dl
except ModuleNotFoundError:
    import data_loader as dl
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, 
    average_precision_score, log_loss, brier_score_loss,
)

def save_csv(folder, file_name, df):
    """Save a DataFrame as data/<folder>/<file_name>, which must have a .csv extension."""
    file = Path(file_name)
    if file.suffix.lower() != ".csv":
        return f"file name must be a csv"
    output_path = dl.get_dir_root() / "data" / folder / file_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index = False)
    print("The file has been successfully updated")


"""EDA Functions"""
def plot_spearman_corr(subset, title):
  """ This function receives a df subset and creates a heatmap of the correlation matrix """
  df_num = subset.select_dtypes(include=["number"])
  corr = df_num.corr(method='spearman')
  plt.figure(figsize=(15, 10))
  sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, linewidths=.5)
  plt.title(title)
  plt.tight_layout()
  plt.show()

def boxplot_hist(data_frame, name_col, color_name = 'green'):
  """Plot a histogram and a boxplot of one column, side by side."""
  fig, (ax1,ax2) = plt.subplots(1,2 , figsize = (16,4))
  sns.histplot(ax = ax1, data = data_frame[name_col], color = 'royalblue')
  sns.boxplot(ax=ax2, data = data_frame, x = name_col, color = color_name)
  plt.show()


"""Prepare data"""
def drop_feats(df, feats_to_drop):
    """Return a copy of the DataFrame without the given columns, ignoring those that do not exist."""
    df_copy = df.drop(feats_to_drop, axis = 1, errors="ignore")
    return df_copy

def prepare_df_for_modeling(df_clean, test_size=0.2):
    """Split the data into stratified train and test sets, with Churn Value as the target."""
    X = df_clean.drop("Churn Value", axis = 1)
    y = df_clean["Churn Value"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    return X_train, X_test, y_train, y_test


"""Evaluate model"""
def evaluate(y_true, prob, threshold, dataset):
    """Return a dict with the classification scores of the probabilities at the given threshold."""
    pred = prob >= threshold
    return {
        "dataset": dataset,
        "threshold": round(threshold, 3),
        "accuracy": round(accuracy_score(y_true, pred), 3),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, pred), 3),
        "precision": round(precision_score(y_true, pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, pred), 3),
        "f1": round(f1_score(y_true, pred), 3),
        "roc_auc": round(roc_auc_score(y_true, prob), 3),
        "pr_auc": round(average_precision_score(y_true, prob), 3)
    }
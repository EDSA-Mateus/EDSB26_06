import scipy.stats as stats
from scipy.stats import chi2_contingency
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import RFE
from sklearn.linear_model import LassoCV


def skf_splits(X, y):
    """Yield the train and validation data of each of the 5 stratified folds."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for train_index, val_index in skf.split(X, y):
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]
        yield X_train, X_val, y_train, y_val


## CAT FEATURES
def apply_chisquare(X, y, var, alpha=0.05):
    """Run a chi-square test between a categorical feature and the target, and print whether the feature is important."""
    dfObserved = pd.crosstab(y, X)
    chi2, p, dof, expected = stats.chi2_contingency(dfObserved.values)
    dfExpected = pd.DataFrame(
        expected, columns=dfObserved.columns, index=dfObserved.index
    )
    if p < alpha:
        result = "{0} is IMPORTANT for Prediction".format(var)
    else:
        result = "{0} is NOT an important predictor. (Discard {0} from model)".format(
            var
        )
    print(result)


def select_best_cat_features(X, y, cat_feats = []):
    """Run the chi-square test on each categorical feature, in every fold."""
    count = 1

    ############################################## APPLY SKF ######################################################
    for X_train, X_val, y_train, y_val in skf_splits(X, y):

        #################################### SELECT FEATURES WITH CHI-SQUARE #######################################
        print(
            "_________________________________________________________________________________________________\n"
        )
        print(
            "                                     SPLIT "
            + str(count)
            + "                                    \n"
        )

        # check which features to use using chi-square
        X_train_cat = X_train[cat_feats].copy()
        for var in X_train_cat:
            apply_chisquare(X_train_cat[var], y_train, var)

        count += 1


# NUM FEATURES
RED = "\033[91m"
GREEN = "\033[92m"
BOLD = "\033[1m"
RESET = "\033[0m"

VAR_THRESHOLD = 0.1


# Feature Variances
def print_variances(X_train, numerical_columns, threshold=VAR_THRESHOLD):
    """Print the variance of each numeric feature, and return those at or below the threshold."""
    variances = X_train[numerical_columns].var().sort_values(ascending=False)

    width = max(len(str(c)) for c in variances.index) + 2

    for feature, var in variances.items():
        line = f"{feature:<{width}} {var:>12.2f}"
        if var <= threshold:
            print(f"{RED}{line}   <-- LOW VARIANCE (<= {threshold}){RESET}")
        else:
            print(f"{GREEN}{line}{RESET}")

    low_var = variances[variances <= threshold].index.tolist()
    print(f"\n{BOLD}Low-variance features ({len(low_var)}):{RESET} {low_var}")
    return low_var


def select_features_variance(X, y, threshold=VAR_THRESHOLD):
    """Return the numeric features with low variance in all folds."""
    numerical_columns = X.select_dtypes(include=[np.number]).columns
    low_var_per_split = []

    for count, (X_train, X_val, y_train, y_val) in enumerate(skf_splits(X, y), start=1):
        print("_" * 97 + "\n")
        print(f"{BOLD}{'SPLIT ' + str(count):^97}{RESET}\n")

        low_var = print_variances(X_train, numerical_columns, threshold)
        low_var_per_split.append(set(low_var))

    if low_var_per_split:
        consistent = set.intersection(*low_var_per_split)
        print("_" * 97 + "\n")
        print(f"{BOLD}Low variance in ALL splits:{RESET} {sorted(consistent)}")
        return sorted(consistent)


# Correlation table
def color(val, threshold=0.8):
    """Red for correlations above the threshold, grey for the diagonal (1.0), black otherwise."""
    if val == 1:
        return "color: grey"
    elif val > threshold:
        return "color: red"
    return "color: black"

def get_high_corr_pairs(corr_matrix, threshold=0.8):
    """Return a DataFrame with every feature pair whose correlation is above the threshold."""
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    pairs = (
        upper.stack()  # NaNs (lower triangle + diagonal) are dropped
        .reset_index()
    )
    pairs.columns = ["Feature 1", "Feature 2", "Correlation"]

    return (
        pairs[pairs["Correlation"] > threshold]
        .sort_values("Correlation", ascending=False)
        .reset_index(drop=True)
    )

def redundant_features(X, y, threshold=0.8):
    """Find highly correlated feature pairs in every fold, and summarize how often each pair appears."""
    all_pairs = []

    for count, (X_train, X_val, y_train, y_val) in enumerate(skf_splits(X, y), start=1):
        print("_" * 97 + "\n")
        print(f"{'SPLIT ' + str(count):^97}\n")

        numeric = X_train.select_dtypes(include=[np.number])
        corr_matrix = numeric.corr(method="spearman").abs()
        display(corr_matrix.style.map(color, threshold=threshold))

        pairs = get_high_corr_pairs(corr_matrix, threshold)
        print(f"Pairs with correlation > {threshold}: {len(pairs)}")
        if not pairs.empty:
            display(pairs)

        pairs["Split"] = count
        all_pairs.append(pairs)

    all_pairs = pd.concat(all_pairs, ignore_index=True)

    if not all_pairs.empty:
        summary = (
            all_pairs.groupby(["Feature 1", "Feature 2"])
            .agg(
                Splits=("Split", "nunique"),
                Mean_Correlation=("Correlation", "mean"),
            )
            .sort_values(["Splits", "Mean_Correlation"], ascending=False)
            .reset_index()
        )
        print("_" * 97 + "\n")
        print(f"Pairs above {threshold}, with the number of splits where they appear:")
        return summary

    print(f"No pairs above {threshold} in any split.")
    return all_pairs


# one-hot encoder
def map_binaries(df, yes_no_cols):
    """Return a copy of the DataFrame with the Yes/No columns mapped to 1/0."""
    df = df.copy()
    for c in yes_no_cols:
        df[c] = df[c].map({"Yes": 1, "No": 0})
    return df

def encode_data(dataset, encoder=None, fit_encoder=True, return_encoder=False):
    """One-hot encode the non-numeric columns, or align them with a previously fitted encoder."""
    data = dataset.copy()
    cat_cols = [c for c in data.columns if not pd.api.types.is_numeric_dtype(data[c])]

    if fit_encoder or encoder is None:
        transformed = pd.get_dummies(data, columns=cat_cols, drop_first=True, dtype=float)
        encoder = {"col_blueprint": transformed.columns.tolist()}
    else:
        transformed = pd.get_dummies(data, columns=cat_cols, drop_first=False, dtype=float)
        transformed = transformed.reindex(columns=encoder["col_blueprint"], fill_value=0.0)

    return (transformed, encoder) if return_encoder else transformed

# DT
def plot_importance(variables, name):
    """Plot the given feature values as a sorted horizontal bar chart."""
    imp_features = variables.sort_values()
    plt.figure(figsize=(4, 5))
    imp_features.plot(kind="barh")
    plt.title("Feature importance using " + name + " Model")
    plt.show()


def apply_dt(X_train, y_train):
    """Fit a decision tree, plot its feature importances and return them."""
    dt = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    feature_importances = pd.Series(dt.feature_importances_, index=X_train.columns)
    plot_importance(feature_importances, "DT")
    return feature_importances


def select_best_features_dt(X, y, cat_feats=None):
    """Compute the decision tree feature importances in every fold, and return them with their mean and std."""
    all_importances = []

    for count, (X_train, X_val, y_train, y_val) in enumerate(skf_splits(X, y), start=1):
        print("_" * 97 + "\n")
        print(f"{'SPLIT ' + str(count):^97}\n")

        X_train = X_train.drop(columns=[cat_feats], axis = 1, errors = "ignore")

        feature_importances = apply_dt(X_train, y_train)
        all_importances.append(feature_importances.rename(f"Split {count}"))

    importance_table = pd.concat(all_importances, axis=1)

    summary = pd.DataFrame(
        {
            "Mean Importance": importance_table.mean(axis=1),
            "Std": importance_table.std(axis=1),
        }
    ).sort_values("Mean Importance", ascending=False)

    final_table = pd.concat([summary, importance_table.loc[summary.index]], axis=1)

    print("_" * 97 + "\n")
    print(f"{'FINAL TABLE (MEAN OF SPLITS)':^97}\n")
    plot_importance(summary["Mean Importance"], "DT (mean of splits)")
    return final_table


# RFE
def apply_rfe(X_train, y_train, est, n_features=10):
    """Run recursive feature elimination, print the selected features and return the selection mask."""
    rfe = RFE(estimator=est, n_features_to_select=n_features)
    rfe.fit(X=X_train, y=y_train)
    selected_features = pd.Series(rfe.support_, index=X_train.columns)
    print(selected_features[selected_features].index.tolist())
    return selected_features


def apply_lasso(X_train, y_train):
    """Fit LassoCV, plot its coefficients and return them."""
    lasso = LassoCV(cv=5).fit(X_train, y_train)
    coef = pd.Series(lasso.coef_, index=X_train.columns)
    plot_importance(coef, "Lasso")
    return coef


def select_best_features(X, y, pred_module, n_rfe=10, dt_threshold=0.01, min_splits=3):
    """Vote on the features with RFE, Lasso and a decision tree across the folds, and return a table with a suggestion for each."""
    rfe_results, lasso_results, dt_results = [], [], []

    ############################################## APPLY SKF ######################################################
    for count, (X_train, X_val, y_train, y_val) in enumerate(skf_splits(X, y), start=1):

        ########################################### SCALE DATA ####################################################
        scaler = MinMaxScaler().fit(X_train)
        X_train_scaled = pd.DataFrame(
            scaler.transform(X_train),
            columns=X_train.columns,
            index=X_train.index,  # keep the index aligned with y_train
        )

        ######################################### SELECT FEATURES #################################################
        print("_" * 97 + "\n")
        print(f"{'SPLIT ' + str(count):^97}\n")

        print("------------------ RFE ----------------------")
        rfe_results.append(apply_rfe(X_train_scaled, y_train, pred_module(random_state=42), n_rfe))

        print("\n----------------- LASSO ----------------------")
        lasso_results.append(apply_lasso(X_train_scaled, y_train))

        print("\n------------------ DT -----------------------")
        dt_results.append(apply_dt(X_train_scaled, y_train))

    ############################################## FINAL TABLE ####################################################
    rfe_df = pd.concat(rfe_results, axis=1)
    lasso_df = pd.concat(lasso_results, axis=1)
    dt_df = pd.concat(dt_results, axis=1)

    table = pd.DataFrame(
        {
            "RFE": rfe_df.sum(axis=1),                          # splits where selected (0-5)
            "Lasso": (lasso_df.abs() > 1e-8).sum(axis=1),       # splits with non-zero coefficient
            "Lasso Mean Coef": lasso_df.mean(axis=1),
            "DT": (dt_df >= dt_threshold).sum(axis=1),          # splits with importance >= threshold
            "DT Mean Importance": dt_df.mean(axis=1),
        }
    )

    # Votes = number of methods that selected the feature in at least `min_splits` splits
    table["Votes"] = (table[["RFE", "Lasso", "DT"]] >= min_splits).sum(axis=1)
    table["Suggestion"] = np.select(
        [table["Votes"] >= 2, table["Votes"] == 1],
        ["Keep", "Try with and without"],
        default="Remove",
    )
    table = table.sort_values(["Votes", "DT Mean Importance"], ascending=False)

    print("_" * 97 + "\n")
    print(f"{'FINAL TABLE (OUT OF 5 SPLITS)':^97}\n")
    return table
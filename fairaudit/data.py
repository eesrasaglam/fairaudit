import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]


def load_adult(folder="data"):
    train = pd.read_csv(f"{folder}/adult.data", names=ADULT_COLUMNS, skipinitialspace=True)
    test = pd.read_csv(f"{folder}/adult.test", names=ADULT_COLUMNS, skipinitialspace=True,
                skiprows=1)
    df = pd.concat([train, test], ignore_index=True)
    df["income"] = (df["income"].str.replace(".", "", regex=False) == ">50K").astype(int)
    return df.replace("?", "Unknown")


def add_age_group(df, col="age"):
    df = df.copy()
    df["age_group"] = pd.cut(df[col], bins=[-np.inf, 24, 45, np.inf],
                labels=["under_25", "25_45", "over_45"]).astype(str)
    return df


def split_data(df, target, strat_col, seed=42):
    df = df.drop_duplicates().reset_index(drop=True)  # before splitting
    strat = df[target].astype(str) + "_" + df[strat_col].astype(str)
    train, rest = train_test_split(df, test_size=0.4, stratify=strat, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=strat.loc[rest.index],
                random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def make_preprocessor(X):
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
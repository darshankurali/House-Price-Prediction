import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    # Handle missing values
    df = df.dropna()

    # Create a feature for price per room
    df["price_per_room"] = df["price"] / (df["bedrooms"] + 1)

    # Convert binary categorical values to numeric
    df = df.replace({"yes": 1, "no": 0})

    X = df.drop("price", axis=1)
    y = df["price"]

    # Convert remaining categorical columns to one-hot encoding
    X = pd.get_dummies(X, drop_first=True)

    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y

import joblib
def predict(sample):
    model = joblib.load("models/model.pkl")
    return model.predict([sample])
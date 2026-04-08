from src.preprocess import load_data, preprocess
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict
def main():
    df = load_data("data/Housing.csv")
    X, y = preprocess(df)
    model, X_test, y_test = train_model(X, y)
    evaluate_model(model, X_test, y_test)
    sample = X_test[0]
    print(f"Predicted Price: {predict(sample)}")
if __name__ == "__main__":
    main()
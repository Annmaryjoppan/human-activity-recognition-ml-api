import pandas as pd
from preprocessing import load_data, preprocess_data
from train import train_model
from evaluate import evaluate_model

def main():
    # Load dataset
    X_train, X_test, y_train, y_test = load_data()

    # Flatten labels
    y_train = y_train.values.ravel()
    y_test = y_test.values.ravel()

    # Preprocess (scaling)
    X_train, X_test = preprocess_data(X_train, X_test)

    # Train model
    model = train_model(X_train, y_train)

    # Evaluate model
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()
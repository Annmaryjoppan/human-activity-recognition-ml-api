from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    activity_names = [
        "Walking",
        "Walking Upstairs",
        "Walking Downstairs",
        "Sitting",
        "Standing",
        "Laying"
    ]

    accuracy = accuracy_score(y_test, y_pred) * 100
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nClassification Report:\n")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=activity_names
        )
    )

    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, y_pred))

    # plot confusion matrix
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=activity_names
    )

    plt.title("Human Activity Recognition - Confusion Matrix")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
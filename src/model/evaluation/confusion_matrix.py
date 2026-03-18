from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix


def generate_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    save_path_png="reports/confusion_matrix/confusion_matrix.png",
    save_path_csv="reports/confusion_matrix/confusion_matrix.csv"
):
    cm = confusion_matrix(y_true, y_pred)

    save_path_png = Path(save_path_png)
    save_path_csv = Path(save_path_csv)

    save_path_png.parent.mkdir(parents=True, exist_ok=True)
    save_path_csv.parent.mkdir(parents=True, exist_ok=True)

    df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)
    df_cm.to_csv(save_path_csv)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = range(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path_png)
    plt.close()

    print(f"Confusion matrix opgeslagen als PNG: {save_path_png}")
    print(f"Confusion matrix opgeslagen als CSV: {save_path_csv}")


if __name__ == "__main__":
    # voorbeelddata
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 0, 2, 1]
    class_names = ["Class A", "Class B", "Class C"]

    generate_confusion_matrix(y_true, y_pred, class_names)
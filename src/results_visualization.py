import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
class ResultsManager:
    def __init__(self, class_names: list[str],save_dir: str = "../diagram_results"):
        self.class_names = class_names
        self.save_dir = save_dir

    def _get_experiment_dir(self, experiment_name: str) -> str:
        exp_dir = os.path.join(self.save_dir, experiment_name)
        os.makedirs(exp_dir, exist_ok=True)
        return exp_dir


    def load_experiment(json_path: str) -> dict:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def plot_learning_curves(self, history: dict, chart_title: str, experiment_name: str):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        epochs = np.arange(1, len(history["train_loss"]) + 1)

        metrics = [
            ("train_acc", "val_acc", "Accuracy"),
            ("train_loss", "val_loss", "Loss"),
        ]

        for ax, (train_key, val_key, ylabel) in zip(axes, metrics):
            ax.plot(epochs, history[train_key], label="train")
            ax.plot(epochs, history[val_key], label="validation")
            ax.set(xlabel="Epoch", ylabel=ylabel)
            ax.set_xticks(epochs)
            ax.legend()
            ax.grid(alpha=0.3)

        fig.suptitle(f"Przebieg uczenia: {chart_title}")
        plt.tight_layout()
        exp_dir = self._get_experiment_dir(experiment_name)
        save_path = os.path.join(exp_dir, f"{experiment_name}_learning_curves.png")
        plt.savefig(save_path)
        plt.show()

    def get_classification_metrics(self, y_true, y_pred, chart_title: str, experiment_name: str) -> dict:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        }
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            digits=4,
            zero_division=0,
        )
        header = f" Raport klasyfikacji: {chart_title} \n"
        full_report = header + report
        print(full_report)

        if experiment_name:
            exp_dir = self._get_experiment_dir(experiment_name)
            report_path = os.path.join(exp_dir, f"{experiment_name}_classification_report.txt")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(full_report)

        return metrics

    def plot_confusion_matrix(self, y_true, y_pred, chart_title: str, experiment_name: str):
        fig, ax = plt.subplots(figsize=(9, 9))
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=list(range(len(self.class_names))),
            display_labels=self.class_names,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=90,
        )
        plt.title(f"Macierz pomyłek: {chart_title}")
        plt.tight_layout()
        exp_dir = self._get_experiment_dir(experiment_name)
        save_path = os.path.join(exp_dir, f"{experiment_name}_confusion_matrix.png")
        plt.savefig(save_path)
        plt.show()

    def plot_sample_predictions(self, images, y_true, y_pred, chart_title: str, experiment_name: str):
        correct_idx = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]][:3]
        wrong_idx = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]][:2]
        selected = correct_idx + wrong_idx
        plt.figure(figsize=(10, 4))
        for i, idx in enumerate(selected):
            plt.subplot(1, 5, i + 1)
            plt.imshow(images[idx])
            true_name = self.class_names[y_true[idx]]
            pred_name = self.class_names[y_pred[idx]]
            plt.title(f"True: {true_name}\nPred: {pred_name}")
            plt.axis("off")
        plt.suptitle(f"Przykładowe predykcje: {chart_title}")
        plt.tight_layout()
        exp_dir = self._get_experiment_dir(experiment_name)
        save_path = os.path.join(exp_dir, f"{experiment_name}_sample_predictions.png")
        plt.savefig(save_path)
        plt.show()


if __name__ == "__main__":
    from dataset_manager import DatasetManager
    json_path = f"../data_results/model_experiment10_history.json"
    experiment_name = "model_experiment10"
    chart_title = "Size: 5000, batch: 32, lr: 1e-4, epochs: 10, layer4"

    dm = DatasetManager(dataset_size=5000)
    test_images = [sample["image"] for sample in dm.split_dataset["test"]]
    data = ResultsManager.load_experiment(json_path)
    rm = ResultsManager(class_names=dm.class_names)

    rm.plot_learning_curves(
            history=data["history"],
            chart_title=chart_title,
            experiment_name=experiment_name,
        )
    rm.get_classification_metrics(
        y_true=data["y_true"],
        y_pred=data["y_pred"],
        chart_title=chart_title,
        experiment_name=experiment_name,
    )
    rm.plot_confusion_matrix(
        y_true=data["y_true"],
        y_pred=data["y_pred"],
        chart_title=chart_title,
        experiment_name=experiment_name,
    )
    rm.plot_sample_predictions(
        images=test_images,
        y_true=data["y_true"],
        y_pred=data["y_pred"],
        chart_title=chart_title,
        experiment_name=experiment_name,
    )

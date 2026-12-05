import torch
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN

# Datasets to evaluate
datasets = ["cora", "citeseer", "pubmed"]

# Create result directory
save_dir = "result/stage_5_result"
os.makedirs(save_dir, exist_ok=True)

# Store final evaluation results
all_results = {}

for dataset_name in datasets:

    print("\n" + "=" * 50)
    print(f"Running dataset: {dataset_name}")
    print("=" * 50)

    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)

    # Load dataset
    loader = Dataset_Loader(dName=dataset_name)

    loader.dataset_source_folder_path = (
        f"data/stage_5_data/{dataset_name}"
    )

    data = loader.load()

    # Determine model dimensions
    input_dim = data["graph"]["X"].shape[1]

    output_dim = len(torch.unique(data["graph"]["y"]))

    # Initialize GCN
    model = Method_GCN(
        mName="GCN",
        mDescription="Graph Convolutional Network",
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=16,
        dropout=0.5
    )

    # Set hyperparameters
    model.max_epoch = 200
    model.learning_rate = 0.01
    model.weight_decay = 5e-4

    # Assign dataset to model
    model.data = data

    # Train and test
    results = model.run()

    # Evaluation metrics
    true_y = results["true_y"]
    pred_y = results["pred_y"]

    accuracy = accuracy_score(true_y, pred_y)

    precision = precision_score(
        true_y, pred_y, average="macro", zero_division=0
    )

    recall = recall_score(
        true_y, pred_y, average="macro", zero_division=0
    )

    f1 = f1_score(
        true_y, pred_y, average="macro", zero_division=0
    )

    print("\nFinal Evaluation Results")
    print(f"Dataset: {dataset_name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    print("\nClassification Report")
    print(classification_report(
        true_y, pred_y, zero_division=0
    ))

    # Store evaluation results
    all_results[dataset_name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    epochs = range(1, len(results["train_loss"]) + 1)

    # Loss learning curve
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, results["train_loss"],
             label="Training Loss")

    plt.plot(epochs, results["val_loss"],
             label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{dataset_name} - Loss Learning Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"{save_dir}/{dataset_name}_loss.png",
        dpi=300
    )

    plt.close()

    # Accuracy learning curve
    plt.figure(figsize=(8, 5))

    plt.plot(epochs, results["train_acc"],
             label="Training Accuracy")

    plt.plot(epochs, results["val_acc"],
             label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{dataset_name} - Accuracy Learning Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        f"{save_dir}/{dataset_name}_accuracy.png",
        dpi=300
    )

    plt.close()


# Final comparison of all datasets
print("\n" + "=" * 65)
print("FINAL DATASET COMPARISON")
print("=" * 65)

print(f"{'Dataset':<12} {'Accuracy':<12} "
      f"{'Precision':<12} {'Recall':<12} {'F1':<12}")

for name, metrics in all_results.items():

    print(
        f"{name:<12} "
        f"{metrics['accuracy']:<12.4f} "
        f"{metrics['precision']:<12.4f} "
        f"{metrics['recall']:<12.4f} "
        f"{metrics['f1']:<12.4f}"
    )
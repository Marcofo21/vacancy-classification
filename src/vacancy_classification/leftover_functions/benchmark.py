"""Benchmark utilities for evaluating text classification models."""

import numpy as np
import pandas as pd
import evaluate


def compute_classification_metrics(y_true, y_pred):
    """Compute accuracy and F1 for binary classification.

    Args:
        y_true: Ground truth labels (0/1).
        y_pred: Predicted labels (0/1).

    Returns:
        Dict with 'accuracy' and 'f1' scores.

    """
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    return {
        "accuracy": accuracy_metric.compute(references=y_true, predictions=y_pred)["accuracy"],
        "f1": f1_metric.compute(references=y_true, predictions=y_pred, average="binary")["f1"],
    }


def convert_string_labels_to_binary(labels, positive_label="Yes"):
    """Convert string labels to binary integers.

    Args:
        labels: Iterable of string labels.
        positive_label: String that maps to 1.

    Returns:
        List of 0/1 integers.

    """
    return [1 if label == positive_label else 0 for label in labels]


def run_zero_shot_benchmark(df, text_column, label_column, classify_fn):
    """Run zero-shot classification and compute metrics.

    Args:
        df: DataFrame with text and labels.
        text_column: Name of column containing input text.
        label_column: Name of column containing ground truth (0/1).
        classify_fn: Function that takes text and returns 'Yes'/'No'.

    Returns:
        Dict with predictions and metrics.

    """
    predictions = [classify_fn(text) for text in df[text_column]]
    y_true = df[label_column].tolist()
    y_pred = convert_string_labels_to_binary(predictions)
    metrics = compute_classification_metrics(y_true, y_pred)
    return {"predictions": predictions, "metrics": metrics}


def print_benchmark_results(metrics, model_name="Model"):
    """Print formatted benchmark results.

    Args:
        metrics: Dict with 'accuracy' and 'f1' keys.
        model_name: Name to display in output.

    """
    print(f"{model_name} Results:")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")
    print(f"  F1:       {metrics['f1']:.3f}")

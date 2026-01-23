"""Zero-shot classification utilities using NLI models."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from transformers import pipeline


def create_zeroshot_classifier(model_name="facebook/bart-large-mnli", device="cuda"):
    """Initialize zero-shot classification pipeline.

    Args:
        model_name: HuggingFace model identifier for NLI.
        device: Device for inference.

    Returns:
        HuggingFace zero-shot-classification pipeline.

    """
    return pipeline(
        "zero-shot-classification",
        model=model_name,
        device=device,
        trust_remote_code=True,
    )


def classify_batch(texts, classifier, candidate_labels, hypothesis_template):
    """Classify a batch of texts using zero-shot inference.

    Args:
        texts: List of text strings to classify.
        classifier: Zero-shot classification pipeline.
        candidate_labels: List of possible class labels.
        hypothesis_template: Template with {} placeholder for labels.

    Returns:
        Tuple of (predicted_labels, scores).

    """
    outputs = classifier(
        texts,
        candidate_labels,
        hypothesis_template=hypothesis_template,
        multi_label=False,
    )
    predicted_labels = [out["labels"][0] for out in outputs]
    scores = [out["scores"][0] for out in outputs]
    return predicted_labels, scores


def run_zeroshot_evaluation(df, text_column, label_column, classifier, candidate_labels, hypothesis_template):
    """Run zero-shot classification and compute metrics.

    Args:
        df: DataFrame with text and labels.
        text_column: Name of text column.
        label_column: Name of label column (string labels matching candidate_labels).
        classifier: Zero-shot classification pipeline.
        candidate_labels: List of possible class labels.
        hypothesis_template: Template with {} placeholder.

    Returns:
        Dict with predictions, scores, accuracy, and f1.

    """
    texts = df[text_column].tolist()
    true_labels = df[label_column].tolist()
    predicted_labels, scores = classify_batch(texts, classifier, candidate_labels, hypothesis_template)

    accuracy = np.mean([t == p for t, p in zip(true_labels, predicted_labels)])
    f1 = f1_score(true_labels, predicted_labels, pos_label=candidate_labels[0])

    return {
        "predicted_labels": predicted_labels,
        "scores": scores,
        "accuracy": accuracy,
        "f1": f1,
    }

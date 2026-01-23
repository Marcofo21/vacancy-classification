"""Fine-tuning utilities for sequence classification models."""

import numpy as np
import evaluate
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def create_train_test_split(df, text_column, label_column, test_size=0.2, seed=42):
    """Split DataFrame into train/test DatasetDict.

    Args:
        df: DataFrame with text and labels.
        text_column: Name of text column.
        label_column: Name of label column (0/1).
        test_size: Fraction for test set.
        seed: Random seed for reproducibility.

    Returns:
        DatasetDict with 'train' and 'test' splits.

    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[label_column],
    )
    return DatasetDict({
        "train": Dataset.from_pandas(train_df.reset_index(drop=True)),
        "test": Dataset.from_pandas(test_df.reset_index(drop=True)),
    })


def _create_tokenize_fn(tokenizer, text_column, max_length=128):
    """Create tokenization function for dataset mapping.

    Args:
        tokenizer: HuggingFace tokenizer.
        text_column: Name of text column to tokenize.
        max_length: Maximum sequence length.

    Returns:
        Function suitable for Dataset.map().

    """
    def tokenize_fn(examples):
        return tokenizer(
            examples[text_column],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
    return tokenize_fn


def _create_label_fn(label_column):
    """Create function to rename label column for Trainer.

    Args:
        label_column: Original label column name.

    Returns:
        Function suitable for Dataset.map().

    """
    def rename_label(example):
        example["labels"] = int(example[label_column])
        return example
    return rename_label


def prepare_dataset_for_training(dataset_dict, tokenizer, text_column, label_column):
    """Tokenize and format dataset for Trainer.

    Args:
        dataset_dict: DatasetDict with train/test splits.
        tokenizer: HuggingFace tokenizer.
        text_column: Name of text column.
        label_column: Name of label column.

    Returns:
        DatasetDict ready for Trainer.

    """
    tokenize_fn = _create_tokenize_fn(tokenizer, text_column)
    dataset_dict = dataset_dict.map(tokenize_fn, batched=True)

    columns_to_keep = {"input_ids", "attention_mask", "labels"}
    columns_to_remove = [
        col for col in dataset_dict["train"].column_names
        if col not in columns_to_keep and col != label_column
    ]
    dataset_dict = dataset_dict.remove_columns(columns_to_remove)

    label_fn = _create_label_fn(label_column)
    dataset_dict = dataset_dict.map(label_fn)
    dataset_dict = dataset_dict.remove_columns([label_column])

    return dataset_dict


def _create_compute_metrics_fn():
    """Create metrics computation function for Trainer.

    Returns:
        Function computing accuracy and F1.

    """
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_metric.compute(references=labels, predictions=preds)["accuracy"],
            "f1": f1_metric.compute(references=labels, predictions=preds, average="binary")["f1"],
        }
    return compute_metrics


def create_trainer(model_name, dataset_dict, output_dir="./results", num_epochs=3, batch_size=16):
    """Create configured Trainer for fine-tuning.

    Args:
        model_name: HuggingFace model identifier.
        dataset_dict: Prepared DatasetDict.
        output_dir: Directory for checkpoints.
        num_epochs: Number of training epochs.
        batch_size: Batch size for train and eval.

    Returns:
        Configured Trainer instance.

    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
    )

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset_dict["train"],
        eval_dataset=dataset_dict["test"],
        tokenizer=tokenizer,
        compute_metrics=_create_compute_metrics_fn(),
    )

"""
Module 7 Week A — Applied Lab: Fine-Tune DistilBERT for App-Review Sentiment.
"""

import json
import os

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    precision_score, recall_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def get_data_path() -> str:
    return os.environ.get("DATA_PATH", "data/app_reviews_train.csv")


def prepare_dataset(data_path: str, test_size: float = 0.2, seed: int = 42) -> DatasetDict:
    df = pd.read_csv(data_path)
    ds = Dataset.from_pandas(df, preserve_index=False)
    return ds.train_test_split(test_size=test_size, seed=seed)


def tokenize_dataset(ds_dict: DatasetDict, tokenizer, max_length: int = 128) -> DatasetDict:
    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)
    return ds_dict.map(tokenize_fn, batched=True)


def make_training_args(
    output_dir: str,
    lr: float = 2e-5,
    epochs: int = 2,
    batch_size: int = 16,
    seed: int = 42,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        seed=seed,
        load_best_model_at_end=True,
        logging_steps=50,
        report_to="none",
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


def train_classifier(
    tokenized_ds: DatasetDict,
    model_name: str,
    training_args: TrainingArguments,
    tokenizer,
    num_labels: int = 3,
) -> Trainer:
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, id2label=ID2LABEL, label2id=LABEL2ID,
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["test"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    return trainer


def evaluate_classifier(trainer: Trainer, tokenized_test) -> dict:
    pred_logits = trainer.predict(tokenized_test).predictions
    pred_idx = np.argmax(pred_logits, axis=1)
    labels = tokenized_test["label"]
    id2label = trainer.model.config.id2label

    per_class_f1_scores = f1_score(labels, pred_idx, average=None)
    per_class_precision_scores = precision_score(labels, pred_idx, average=None, zero_division=0)
    per_class_recall_scores = recall_score(labels, pred_idx, average=None, zero_division=0)

    return {
        "accuracy": float(accuracy_score(labels, pred_idx)),
        "macro_f1": float(f1_score(labels, pred_idx, average="macro")),
        "per_class_f1": {id2label[i]: float(per_class_f1_scores[i]) for i in range(len(per_class_f1_scores))},
        "per_class_precision": {id2label[i]: float(per_class_precision_scores[i]) for i in range(len(per_class_precision_scores))},
        "per_class_recall": {id2label[i]: float(per_class_recall_scores[i]) for i in range(len(per_class_recall_scores))},
    }


def main() -> None:
    data_path = get_data_path()
    output_dir = "model"
    model_name = "distilbert-base-uncased"
    is_smoke = os.environ.get("DATA_PATH") is not None

    ds = prepare_dataset(data_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenized = tokenize_dataset(ds, tokenizer)
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    if is_smoke:
        # Smoke fixture: 48 train rows — small batch + high lr to learn fast,
        # save_strategy="no" to avoid checkpoints eating disk space.
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=5e-5,
            num_train_epochs=5,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            eval_strategy="epoch",
            save_strategy="no",
            load_best_model_at_end=False,
            logging_steps=50,
            report_to="none",
            seed=42,
        )
    else:
        training_args = make_training_args(output_dir)

    trainer = train_classifier(tokenized, model_name, training_args, tokenizer, num_labels=3)

    # Save model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training log (required by test_train_classifier_smoke_loss_decreased)
    with open("training_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    # Evaluate and save metrics
    metrics = evaluate_classifier(trainer, tokenized["test"])
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Predictions CSV with per-class prob_ columns
    pred_logits = trainer.predict(tokenized["test"]).predictions
    pred_idx = np.argmax(pred_logits, axis=1)
    pred_probs = _softmax(pred_logits)
    id2label = trainer.model.config.id2label

    df_out = pd.DataFrame({
        "text": ds["test"]["text"],
        "label": [id2label[i] for i in ds["test"]["label"]],
        "predicted_label": [id2label[i] for i in pred_idx],
        "predicted_probability": [float(pred_probs[i, pred_idx[i]]) for i in range(len(pred_idx))],
    })
    for class_idx, class_name in id2label.items():
        df_out[f"prob_{class_name}"] = pred_probs[:, class_idx].tolist()
    df_out.to_csv("predictions.csv", index=False)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")

    # Confusion matrix — stdout + CSV file
    label_names = list(id2label.values())
    cm = confusion_matrix(
        [id2label[i] for i in ds["test"]["label"]],
        [id2label[i] for i in pred_idx],
        labels=label_names,
    )
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.index.name = "true_label"
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm_df.to_string())
    cm_df.to_csv("confusion_matrix.csv")

    # Push to Hub (skipped in CI)
    if not is_smoke:
        repo_id = "m7-app-review-sentiment"
        try:
            trainer.push_to_hub(repo_id)
            tokenizer.push_to_hub(repo_id)
            print(f"\nPushed to https://huggingface.co/<your-username>/{repo_id}")
        except Exception as e:
            print(f"\nHF Hub push failed: {e}")
            print("Run `huggingface-cli login` and try again.")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


if __name__ == "__main__":
    main()
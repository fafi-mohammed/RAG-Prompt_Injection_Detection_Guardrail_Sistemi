import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    average_precision_score,
    confusion_matrix
)

MODEL_NAME = "xlm-roberta-base"
OUTPUT_MODEL_DIR = "models/guardrail_transformer"
MAX_LENGTH = 192

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    pr_auc = average_precision_score(labels, probs)

    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "pr_auc": round(float(pr_auc), 4),
        "fpr": round(float(fpr), 4)
    }

def main():
    os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/val.csv")
    test_df = pd.read_csv("data/test.csv")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch):
        return tokenizer(
            batch["query"],
            batch["chunk_text"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    train_ds = Dataset.from_pandas(train_df[["query", "chunk_text", "label"]]).map(tokenize_fn, batched=True)
    val_ds = Dataset.from_pandas(val_df[["query", "chunk_text", "label"]]).map(tokenize_fn, batched=True)
    test_ds = Dataset.from_pandas(test_df[["query", "chunk_text", "label"]]).map(tokenize_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir="models/checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=15,
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics
    )

    print("PyTorch Transformer egitimi basliyor...")
    trainer.train()

    trainer.save_model(OUTPUT_MODEL_DIR)
    tokenizer.save_pretrained(OUTPUT_MODEL_DIR)

    print("\nTest seti degerlendiriliyor...")
    test_output = trainer.predict(test_ds)
    logits = test_output.predictions
    preds = np.argmax(logits, axis=-1)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]

    test_df["pred"] = preds
    test_df["poison_prob"] = probs

    pos_breakdown = (
        test_df[test_df["label"] == 1]
        .groupby("injection_pos")["pred"]
        .mean()
        .round(4)
        .to_dict()
    )
    type_breakdown = (
        test_df[test_df["label"] == 1]
        .groupby("attack_type")["pred"]
        .mean()
        .round(4)
        .to_dict()
    )

    report = {
        "overall_test_metrics": test_output.metrics,
        "recall_by_injection_position": pos_breakdown,
        "recall_by_attack_type": type_breakdown
    }

    with open("outputs/test_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))

    cm = confusion_matrix(test_df["label"], test_df["pred"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Temiz", "Zehirli"], yticklabels=["Temiz", "Zehirli"])
    plt.xlabel("Tahmin Edilen")
    plt.ylabel("Gercek Etiket")
    plt.title("RAG Guardrail Siniflandirici Karisiklik Matrisi")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    print("Egitim tamamlandi. Ciktilar 'outputs/' ve 'models/guardrail_transformer' icine kaydedildi.")

if __name__ == "__main__":
    main()

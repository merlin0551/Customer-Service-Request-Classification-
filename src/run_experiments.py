import os
import sys
import json
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=128):
        self.labels = df["label"].tolist()
        texts = df["description"].astype(str).tolist()
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def compute_ece(y_true, probs, n_bins=10):
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = (preds == y_true)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(correct[mask].mean() - confs[mask].mean())
    return float(ece)


def evaluate(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds = probs.argmax(axis=1)

    top3 = np.argsort(probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([y_true[i] in top3[i] for i in range(len(y_true))]))
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
    ece = compute_ece(y_true, probs)
    mean_conf = float(probs.max(axis=1).mean())
    return {
        "val_accuracy": acc,
        "val_top3_accuracy": top3_acc,
        "val_macro_f1": macro_f1,
        "val_weighted_f1": weighted_f1,
        "val_ece": ece,
        "val_mean_conf": mean_conf,
    }


def run_experiment(
    exp_name,
    train_csv="train_corrected_v2.csv",
    model_name="distilbert-base-uncased",
    lr=3e-5,
    epochs=4,
    batch_size=16,
    loss_type="unweighted",
    sampling_type="standard",
    weight_decay=0.01,
    warmup_ratio=0.1,
    label_smoothing=0.0,
    max_length=128,
    save_dir_name=None,
):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(os.path.join(DATA_DIR, train_csv))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "validation.csv"))
    num_labels = 48

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_ds = TextDataset(train_df, tokenizer, max_length=max_length)
    val_ds = TextDataset(val_df, tokenizer, max_length=max_length)

    if sampling_type == "weighted_sqrt":
        counts = train_df["label"].value_counts().to_dict()
        sample_weights = [1.0 / np.sqrt(counts[int(l)]) for l in train_df["label"]]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collator)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)

    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        local_files_only=True,
    ).to(device)

    if loss_type == "weighted_sqrt":
        labels_arr = train_df["label"].values
        classes = np.array(sorted(train_df["label"].unique()))
        bal = compute_class_weight("balanced", classes=classes, y=labels_arr)
        weights = torch.tensor(np.sqrt(bal), dtype=torch.float32).to(device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    else:
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_score = -1.0
    best_metrics = None
    best_epoch = 0

    print(f"\n=== EXPERIMENT: {exp_name} ===", flush=True)
    print(f"train={train_csv} | lr={lr} | epochs={epochs} | bs={batch_size} | loss={loss_type} | samp={sampling_type}", flush=True)

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        metrics = evaluate(model, val_loader, device)
        ep_time = time.time() - ep_t0
        print(
            f"Epoch {epoch}/{epochs} ({ep_time:.1f}s) | loss={total_loss/len(train_loader):.4f} | "
            f"acc={metrics['val_accuracy']:.4f} | top3={metrics['val_top3_accuracy']:.4f} | "
            f"macro_f1={metrics['val_macro_f1']:.4f} | w_f1={metrics['val_weighted_f1']:.4f} | "
            f"ece={metrics['val_ece']:.4f} | conf={metrics['val_mean_conf']:.4f}",
            flush=True,
        )

        # Select best epoch using Macro-F1 + 0.3 * Accuracy to balance minority and overall accuracy
        composite = metrics["val_macro_f1"] + 0.3 * metrics["val_accuracy"]
        if composite > best_score:
            best_score = composite
            best_metrics = metrics.copy()
            best_epoch = epoch
            if save_dir_name:
                out_dir = os.path.join(MODELS_DIR, save_dir_name)
                os.makedirs(out_dir, exist_ok=True)
                model.save_pretrained(out_dir)
                tokenizer.save_pretrained(out_dir)
                id2label = {
                    str(i): str(train_df[train_df["label"] == i]["category"].iloc[0])
                    for i in range(num_labels)
                }
                with open(os.path.join(out_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
                    json.dump(id2label, f, indent=4, ensure_ascii=False)

    total_time = time.time() - t_start
    row = {
        "experiment_name": exp_name,
        "train_data": train_csv,
        "model_name": model_name,
        "learning_rate": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "loss_function": loss_type,
        "sampling_strategy": sampling_type,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "label_smoothing": label_smoothing,
        "best_epoch": best_epoch,
        "val_accuracy": round(best_metrics["val_accuracy"], 4),
        "val_top3_accuracy": round(best_metrics["val_top3_accuracy"], 4),
        "val_macro_f1": round(best_metrics["val_macro_f1"], 4),
        "val_weighted_f1": round(best_metrics["val_weighted_f1"], 4),
        "val_ece": round(best_metrics["val_ece"], 4),
        "val_mean_conf": round(best_metrics["val_mean_conf"], 4),
        "runtime_sec": round(total_time, 1),
    }

    res_path = os.path.join(RESULTS_DIR, "experiment_results.csv")
    if os.path.exists(res_path):
        prev = pd.read_csv(res_path)
        prev = prev[prev["experiment_name"] != exp_name]
        out_df = pd.concat([prev, pd.DataFrame([row])], ignore_index=True)
    else:
        out_df = pd.DataFrame([row])
    out_df.to_csv(res_path, index=False, encoding="utf-8")
    print(f"Saved result for {exp_name} to {res_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    args = parser.parse_args()

    if args.exp == "exp1_unweighted_lr3e5":
        run_experiment(
            "exp1_unweighted_lr3e5",
            lr=3e-5,
            epochs=4,
            batch_size=16,
            loss_type="unweighted",
            sampling_type="standard",
            save_dir_name="exp1_unweighted",
        )
    elif args.exp == "exp2_weighted_sqrt_orig":
        run_experiment(
            "exp2_weighted_sqrt_orig",
            train_csv="train.csv",
            lr=3e-5,
            epochs=5,
            batch_size=16,
            loss_type="weighted_sqrt",
            sampling_type="standard",
            save_dir_name="exp2_weighted_sqrt_orig",
        )
    elif args.exp == "exp3_sampler_sqrt_orig":
        run_experiment(
            "exp3_sampler_sqrt_orig",
            train_csv="train.csv",
            lr=3e-5,
            epochs=5,
            batch_size=16,
            loss_type="unweighted",
            sampling_type="weighted_sqrt",
            save_dir_name="exp3_sampler_sqrt_orig",
        )
    elif args.exp == "exp2_weighted_sqrt_lr3e5":
        run_experiment(
            "exp2_weighted_sqrt_lr3e5",
            lr=3e-5,
            epochs=4,
            batch_size=16,
            loss_type="weighted_sqrt",
            sampling_type="standard",
            save_dir_name="exp2_weighted_sqrt",
        )
    elif args.exp == "exp3_sampler_sqrt_lr3e5":
        run_experiment(
            "exp3_sampler_sqrt_lr3e5",
            lr=3e-5,
            epochs=4,
            batch_size=16,
            loss_type="unweighted",
            sampling_type="weighted_sqrt",
            save_dir_name="exp3_sampler_sqrt",
        )
    elif args.exp == "exp4_unweighted_lr2e5_ep5":
        run_experiment(
            "exp4_unweighted_lr2e5_ep5",
            lr=2e-5,
            epochs=5,
            batch_size=16,
            loss_type="unweighted",
            sampling_type="standard",
            save_dir_name="exp4_unweighted_ep5",
        )
    elif args.exp == "exp5_weighted_sqrt_lr5e5_ep5":
        run_experiment(
            "exp5_weighted_sqrt_lr5e5_ep5",
            lr=5e-5,
            epochs=5,
            batch_size=16,
            loss_type="weighted_sqrt",
            sampling_type="standard",
            save_dir_name="exp5_weighted_lr5e5",
        )

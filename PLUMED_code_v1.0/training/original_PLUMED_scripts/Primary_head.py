import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, roc_auc_score, roc_curve
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, EarlyStoppingCallback
import torch
from datasets import Dataset, DatasetDict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import ParameterGrid

# Load and clean the dataset
df = pd.read_csv("final_emotion_dataset.csv").dropna(subset=['sentence', 'emotion_label1', 'emotion_label2']).drop_duplicates()

print("Examples per label2 after cleaning, before balancing:")
print(df['emotion_label2'].value_counts())

# Keep only the 8 primary emotions (drops neutral and the affective states)
target_labels = ['joy', 'sadness', 'fear', 'anger', 'surprise', 'disgust', 'trust', 'anticipation']
df_filtered = df[df['emotion_label2'].isin(target_labels)].copy()

samples_per_label = 1200
df_balanced = df_filtered.groupby('emotion_label2').apply(
    lambda x: x.sample(n=samples_per_label, replace=False, random_state=42) if len(x) >= samples_per_label else None
).dropna().reset_index(drop=True)

print("Examples per label2 after balancing:")
print(df_balanced['emotion_label2'].value_counts())

label_encoder = LabelEncoder()
df_balanced['Label'] = label_encoder.fit_transform(df_balanced['emotion_label2'])
num_labels = len(label_encoder.classes_)
np.save('label_encoder_classes.npy', label_encoder.classes_)

# Train / validation / test split
train_texts, temp_texts, train_labels, temp_labels = train_test_split(
    df_balanced['sentence'], df_balanced['Label'],
    test_size=0.3, stratify=df_balanced['Label'], random_state=42
)
valid_texts, test_texts, valid_labels, test_labels = train_test_split(
    temp_texts, temp_labels,
    test_size=0.66, stratify=temp_labels, random_state=42
)

def create_dataset_dict(texts, labels):
    return Dataset.from_pandas(pd.DataFrame({'text': texts, 'label': labels}))

hf_dataset = DatasetDict({
    'train': create_dataset_dict(train_texts, train_labels),
    'validation': create_dataset_dict(valid_texts, valid_labels),
    'test': create_dataset_dict(test_texts, test_labels)
})

def tokenize(batch, tokenizer):
    return tokenizer(batch['text'], padding=True, truncation=True, max_length=256)

def compute_metrics(p):
    pred_labels = p.predictions.argmax(axis=-1)
    return {
        'accuracy': accuracy_score(p.label_ids, pred_labels),
        'f1': f1_score(p.label_ids, pred_labels, average="weighted"),
        'precision': precision_score(p.label_ids, pred_labels, average="weighted"),
        'recall': recall_score(p.label_ids, pred_labels, average="weighted"),
    }

def plot_confusion_matrix(y_true, y_pred, labels, dataset_type):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {dataset_type}")
    plt.savefig(f"Models_9_finetuning/{dataset_type}_confusion_matrix.png")
    plt.close()

def plot_roc_curve(y_true, y_scores, num_labels, dataset_type):
    plt.figure(figsize=(10, 7))
    y_true = y_true.cpu().detach().numpy() if isinstance(y_true, torch.Tensor) else y_true
    for i in range(num_labels):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_scores[:, i])
        plt.plot(fpr, tpr, label=f"Class {i}")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {dataset_type}")
    plt.legend()
    plt.savefig(f"Models_9_finetuning/{dataset_type}_roc_curve.png")
    plt.close()

def save_model_and_tokenizer(model, tokenizer, model_name):
    model.save_pretrained(f"Models_9_finetuning/{model_name}-finetuned")
    tokenizer.save_pretrained(f"Models_9_finetuning/{model_name}-finetuned")
    torch.save(model.classifier.state_dict(), f"Models_9_finetuning/{model_name}-finetuned/classifier.pth")
    print(f"Model, tokenizer, and classifier head saved to 'Models_9_finetuning/{model_name}-finetuned'.")

def train_and_evaluate(model_ckpt, model_name, learning_rate, batch_size, weight_decay):
    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
    hf_dataset_tokenized = hf_dataset.map(lambda batch: tokenize(batch, tokenizer), batched=True)
    hf_dataset_tokenized.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=num_labels).to("cuda" if torch.cuda.is_available() else "cpu")

    for param in model.base_model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    training_args = TrainingArguments(
        output_dir=f"Models_9_finetuning/{model_name}-finetuned",
        num_train_epochs=12,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        weight_decay=weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        greater_is_better=True,
        logging_dir=f"Models_9_finetuning/logs/{model_name}",
        logging_steps=50,
        report_to="none",
        save_total_limit=1
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=hf_dataset_tokenized["train"],
        eval_dataset=hf_dataset_tokenized["validation"],
        tokenizer=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )

    trainer.train()

    eval_metrics = trainer.evaluate(hf_dataset_tokenized["test"])
    print(f"\nTest Metrics for {model_name}:")
    print(f"- Accuracy: {eval_metrics['eval_accuracy']:.4f}")
    print(f"- Precision: {eval_metrics['eval_precision']:.4f}")
    print(f"- F1 Score: {eval_metrics['eval_f1']:.4f}")
    print(f"- Recall: {eval_metrics['eval_recall']:.4f}")

    predictions = trainer.predict(hf_dataset_tokenized["test"])
    y_pred = predictions.predictions.argmax(axis=-1)
    y_true = hf_dataset_tokenized["test"]['label']

    plot_confusion_matrix(y_true, y_pred, label_encoder.classes_, "Test Set")
    plot_roc_curve(y_true, predictions.predictions, num_labels, "Test Set")

    save_model_and_tokenizer(model, tokenizer, model_name)

# Configuration
model_ckpt = "sentence-transformers/all-roberta-large-v1"
model_name = "all-roberta-large-v1"
learning_rate = 3e-5
batch_size = 16
weight_decay = 0.001

# Training and evaluation
train_and_evaluate(model_ckpt, model_name, learning_rate, batch_size, weight_decay)

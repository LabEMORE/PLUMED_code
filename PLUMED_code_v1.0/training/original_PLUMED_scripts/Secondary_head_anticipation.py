import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, roc_auc_score, roc_curve
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, EarlyStoppingCallback
import torch
from datasets import Dataset, DatasetDict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import ParameterGrid

# Load and clean the dataset
df = pd.read_csv("final_emotion_dataset.csv").dropna(subset=['sentence', 'emotion_label1', 'emotion_label2']).drop_duplicates()

print("Examples per label after cleaning, before balancing:")
print(df['emotion_label1'].value_counts())
print(df['emotion_label2'].value_counts())

# Keep only the labels of this emotion family
main_labels = ['anticipation', 'vigilance', 'interest']
df_filtered = df[df['emotion_label1'].isin(main_labels)].copy()

min_samples = 600
df_balanced = df_filtered.groupby('emotion_label1').apply(lambda x: x.sample(n=min_samples, replace=True) if len(x) < min_samples else x.sample(n=min_samples)).reset_index(drop=True)

print("Examples per label after balancing:")
print(df_balanced['emotion_label1'].value_counts())

label_encoder = LabelEncoder()
df_balanced['Label'] = label_encoder.fit_transform(df_balanced['emotion_label1'])
num_labels = len(label_encoder.classes_)
np.save('label_encoder_classes_anticipation.npy', label_encoder.classes_)

# Train / validation / test split (the test split is kept for the final evaluation)
train_texts, temp_texts, train_labels, temp_labels = train_test_split(df_balanced['sentence'], df_balanced['Label'], test_size=0.3, stratify=df_balanced['Label'], random_state=42)
valid_texts, test_texts, valid_labels, test_labels = train_test_split(temp_texts, temp_labels, test_size=0.66, stratify=temp_labels, random_state=42)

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

def plot_confusion_matrix(y_true, y_pred, labels, dataset_type, model_name):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {dataset_type}")
    plt.savefig(f"models_anticipation/{model_name}_confusion_matrix.png")
    plt.close()

def plot_roc_curve(y_true, y_scores, num_labels, dataset_type, model_name):
    plt.figure(figsize=(10, 7))
    y_true = y_true.cpu().detach().numpy()
    for i in range(num_labels):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_scores[:, i])
        plt.plot(fpr, tpr, label=f"Class {i}")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {dataset_type}")
    plt.legend()
    plt.savefig(f"models_anticipation/{model_name}_roc_curve.png")
    plt.close()

def save_model_and_tokenizer(model, tokenizer, model_name):
    # Save the full model (pre-trained encoder + classification head)
    model.save_pretrained(f"models_anticipation/{model_name}-finetuned")
    
    # Save the tokenizer
    tokenizer.save_pretrained(f"models_anticipation/{model_name}-finetuned")
    
    # Save the classification head separately
    torch.save(model.classifier.state_dict(), f"models_anticipation/{model_name}-finetuned/classifier.pth")
    print(f"Model, tokenizer, and classifier head saved to 'models_anticipation/{model_name}-finetuned'.")

# Callback that tracks the training loss
class LossCallback(TrainerCallback):
    def __init__(self):
        self.losses = []
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and 'loss' in logs:
            # Record the loss during training
            self.losses.append(logs['loss'])
            print(f"Epoch {state.epoch} - Loss: {logs['loss']}")
    
    def plot_loss(self, model_name):
        # Plot the loss
        plt.plot(range(len(self.losses)), self.losses, 'ro')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss per Epoch")
        plt.savefig(f"models_anticipation/{model_name}_training_loss.png")
        plt.close()

def train_and_evaluate(model_ckpt, model_name, learning_rate, batch_size, weight_decay):
    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)

    # Tokenize the data
    hf_dataset_tokenized = hf_dataset.map(lambda batch: tokenize(batch, tokenizer), batched=True)

    # Set the dataset format with the required columns
    hf_dataset_tokenized.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=num_labels).to("cuda" if torch.cuda.is_available() else "cpu")

    # Freeze all encoder parameters except the classification head
    for param in model.base_model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Training arguments
    training_args = TrainingArguments(
        output_dir=f"models_anticipation/{model_name}-finetuned",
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
        logging_dir=f"logs/{model_name}",
        logging_steps=50,
        report_to="none",
        save_total_limit=1
    )

    loss_callback = LossCallback()

    trainer = Trainer(
        model=model,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=hf_dataset_tokenized["train"],
        eval_dataset=hf_dataset_tokenized["validation"],
        tokenizer=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2), loss_callback]
    )

    trainer.train()

    # Plot the final loss curve
    loss_callback.plot_loss(model_name)

    # Final evaluation on the test split
    eval_metrics = trainer.evaluate(hf_dataset_tokenized["test"])

    print(f"\nTest Metrics for {model_name}:")
    print(f"- Accuracy: {eval_metrics['eval_accuracy']:.4f}")
    print(f"- Precision: {eval_metrics['eval_precision']:.4f}")
    print(f"- F1 Score: {eval_metrics['eval_f1']:.4f}")
    print(f"- Recall: {eval_metrics['eval_recall']:.4f}")

    # Predictions for the confusion matrix and ROC curve
    predictions = trainer.predict(hf_dataset_tokenized["test"])
    y_pred = predictions.predictions.argmax(axis=-1)
    y_true = hf_dataset_tokenized["test"]['label']

    # Confusion matrix and ROC curve on the test split
    plot_confusion_matrix(y_true, y_pred, label_encoder.classes_, "Test Set", model_name)
    plot_roc_curve(y_true, predictions.predictions, num_labels, "Test Set", model_name)

    # Save model, tokenizer and classification head
    save_model_and_tokenizer(model, tokenizer, model_name)

# Model and training settings
model_ckpt = "sentence-transformers/all-roberta-large-v1"
model_name = "Sec_anticipation"

# Hyper-parameters
learning_rate = 3e-5
batch_size = 16
weight_decay = 0.001

# Run training
train_and_evaluate(model_ckpt, model_name, learning_rate, batch_size, weight_decay)

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from collections import Counter
import os

# ==================================================
# Preprocess Text
# ==================================================
def preprocess_text(text, tokenizer):
    encoded = tokenizer(
        text,
        padding='max_length',
        truncation=True,
        return_tensors="pt",
        max_length=256
    )
    return encoded["input_ids"], encoded["attention_mask"]

# ==================================================
# Load Models and Tokenizers
# ==================================================
def load_models():
    print("Loading models...")
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-roberta-large-v1")
    roberta_model = AutoModel.from_pretrained("sentence-transformers/all-roberta-large-v1")
    tokenizer.model_max_length = 256
    t5_model = SentenceTransformer("sentence-transformers/sentence-t5-base")
    print("Models loaded.")
    return tokenizer, roberta_model, t5_model

# ==================================================
# Load Pre-trained Classification Heads
# ==================================================
def load_heads():
    print("Loading pre-trained heads...")
    primary_head = AutoModelForSequenceClassification.from_pretrained("Models_9_finetuning/all-roberta-large-v1-finetuned")
    primary_head.eval()

    emotions = ['joy', 'sadness', 'fear', 'anger', 'surprise', 'disgust', 'trust', 'anticipation']
    secondary_heads = {}
    for emo in emotions:
        path = f"models_{emo}/Sec_{emo}-finetuned"
        model = AutoModelForSequenceClassification.from_pretrained(path)
        model.eval()
        secondary_heads[emo] = model

    print("Heads loaded.")
    return primary_head, secondary_heads

# ==================================================
# Load Label Encoders
# ==================================================
def load_label_encoders():
    print("Loading label encoders...")
    with open('label_encoder_classes.npy', 'rb') as f:
        primary_le = LabelEncoder()
        primary_le.classes_ = np.load(f, allow_pickle=True)

    emotions = ['joy', 'sadness', 'fear', 'anger', 'surprise', 'disgust', 'trust', 'anticipation']
    secondary_les = {}
    for emo in emotions:
        with open(f'label_encoder_classes_{emo}.npy', 'rb') as f:
            le = LabelEncoder()
            le.classes_ = np.load(f, allow_pickle=True)
            secondary_les[emo] = le

    print("Encoders loaded.")
    return primary_le, secondary_les

# ==================================================
# Classify Text: Primary and Secondary Emotions
# ==================================================
def classify_text(text, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_ids, attention_mask = preprocess_text(text, tokenizer)
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    primary_head.to(device)

    with torch.no_grad():
        output = primary_head(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(output.logits, dim=-1)
        top3_probs, top3_preds = torch.topk(probs, 3, dim=-1)

    top3_emotions = [primary_le.inverse_transform([i.item()])[0].lower() for i in top3_preds.squeeze()]
    primary_emotion = top3_emotions[0]

    if primary_emotion == "neutral":
        return "neutral", "neutral", top3_emotions

    secondary_head = secondary_heads[primary_emotion].to(device)
    with torch.no_grad():
        sec_out = secondary_head(input_ids=input_ids, attention_mask=attention_mask)
        sec_pred = torch.argmax(F.softmax(sec_out.logits, dim=-1), dim=-1).item()

    secondary_emotion = secondary_les[primary_emotion].inverse_transform([sec_pred])[0].lower()
    return primary_emotion, secondary_emotion, top3_emotions

# ==================================================
# Accuracy per emotional group
# ==================================================
def group_accuracy(y_true, y_pred, group_set):
    indices = [i for i, label in enumerate(y_true) if label in group_set]
    if not indices:
        print(f"No instances found for group {group_set}")
        return None
    correct = sum(1 for i in indices if y_true[i] == y_pred[i])
    return correct / len(indices)

# ==================================================
# Group mapping
# ==================================================
POSITIVE = {'serenity', 'joy', 'ecstasy', 'acceptance', 'trust', 'admiration'}
NEUTRAL = {'neutral', 'interest', 'anticipation', 'vigilance', 'distraction', 'pensiveness', 'surprise', 'amazement', 'annoyance'}
NEGATIVE = {'sadness', 'grief', 'disgust', 'loathing', 'boredom', 'fear', 'terror', 'anger', 'rage', 'apprehension'}

def map_emotion_to_group(emotion):
    if emotion in POSITIVE:
        return 'positive'
    elif emotion in NEUTRAL:
        return 'neutral'
    elif emotion in NEGATIVE:
        return 'negative'
    else:
        return 'unknown'

# ==================================================
# Plot Confusion Matrix
# ==================================================
def plot_detailed_confusion_matrix(y_true, y_pred, labels, title, folder):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    plt.figure(figsize=(12, 10) if len(labels) <= 10 else (20, 16))
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=90, values_format='d')
    plt.title(title)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    os.makedirs(folder, exist_ok=True)
    plt.savefig(f"{folder}/{title.replace(' ', '_')}.png")
    plt.close()

# ==================================================
# Evaluation
# ==================================================
def evaluate_group_only(df, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    primary_head.to(device)
    for h in secondary_heads.values():
        h.to(device)

    y_true_primary, y_pred_primary = [], []
    y_true_secondary, y_pred_secondary = [], []

    y_true_primary_full, y_pred_primary_full = [], []
    y_true_secondary_full, y_pred_secondary_full = [], []

    valid_primary_emotions = [e.lower() for e in primary_le.classes_]
    df = df[df['emotion_label2'].str.lower().isin(valid_primary_emotions)]

    for _, row in df.iterrows():
        sentence = row['sentence']
        true_primary = row['emotion_label2'].lower()
        true_secondary = row['emotion_label1'].lower()

        pred_primary, pred_secondary, _ = classify_text(
            sentence, tokenizer, roberta_model, t5_model,
            primary_head, secondary_heads, primary_le, secondary_les
        )

        y_true_primary.append(true_primary)
        y_pred_primary.append(pred_primary)

        # Full 8-label matrix
        y_true_primary_full.append(true_primary)
        y_pred_primary_full.append(pred_primary)

        if pred_primary == true_primary:
            y_true_secondary.append(true_secondary)
            y_pred_secondary.append(pred_secondary)

            if pred_primary != 'neutral':
                y_true_secondary_full.append(true_secondary)
                y_pred_secondary_full.append(pred_secondary)

    # Group accuracy
    y_true_primary_grp = [map_emotion_to_group(e) for e in y_true_primary]
    y_pred_primary_grp = [map_emotion_to_group(e) for e in y_pred_primary]
    y_true_secondary_grp = [map_emotion_to_group(e) for e in y_true_secondary]
    y_pred_secondary_grp = [map_emotion_to_group(e) for e in y_pred_secondary]

    acc_pos_p = group_accuracy(y_true_primary_grp, y_pred_primary_grp, ['positive'])
    acc_neu_p = group_accuracy(y_true_primary_grp, y_pred_primary_grp, ['neutral'])
    acc_neg_p = group_accuracy(y_true_primary_grp, y_pred_primary_grp, ['negative'])

    acc_pos_s = group_accuracy(y_true_secondary_grp, y_pred_secondary_grp, ['positive'])
    acc_neu_s = group_accuracy(y_true_secondary_grp, y_pred_secondary_grp, ['neutral'])
    acc_neg_s = group_accuracy(y_true_secondary_grp, y_pred_secondary_grp, ['negative'])

    print("\n--- ACCURACY PER EMOTIONAL GROUP - PRIMARY ---")
    print(f"Positive: {acc_pos_p}")
    print(f"Neutral:  {acc_neu_p}")
    print(f"Negative: {acc_neg_p}")

    print("\n--- ACCURACY PER EMOTIONAL GROUP - SECONDARY ---")
    print(f"Positive: {acc_pos_s}")
    print(f"Neutral:  {acc_neu_s}")
    print(f"Negative: {acc_neg_s}")

    # Full-label confusion matrices
    full_folder = 'FullLabelConfusionMatrix'
    primary_labels = sorted(list(set(y_true_primary_full + y_pred_primary_full)))
    secondary_labels = sorted(list(set(y_true_secondary_full + y_pred_secondary_full)))

    plot_detailed_confusion_matrix(
        y_true_primary_full,
        y_pred_primary_full,
        primary_labels,
        "Confusion Matrix - 8 Primary Emotions",
        full_folder
    )

    plot_detailed_confusion_matrix(
        y_true_secondary_full,
        y_pred_secondary_full,
        secondary_labels,
        "Confusion Matrix - 24 Secondary Emotions (no neutral)",
        full_folder
    )

    return {
        "primary_group_accuracy": {"positive": acc_pos_p, "neutral": acc_neu_p, "negative": acc_neg_p},
        "secondary_group_accuracy": {"positive": acc_pos_s, "neutral": acc_neu_s, "negative": acc_neg_s},
    }

# ==================================================
# MAIN
# ==================================================
if __name__ == "__main__":
    df = pd.read_csv("Test_data.csv")
    tokenizer, roberta_model, t5_model = load_models()
    primary_head, secondary_heads = load_heads()
    primary_le, secondary_les = load_label_encoders()
    evaluate_group_only(df, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les)

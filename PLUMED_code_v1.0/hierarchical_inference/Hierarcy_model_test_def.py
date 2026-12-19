import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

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
# Evaluate Dataset
# ==================================================
def evaluate(df, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    primary_head.to(device)
    for h in secondary_heads.values():
        h.to(device)

    y_true_primary, y_pred_primary = [], []
    y_true_secondary, y_pred_secondary = [], []

    valid_primary_emotions = [e.lower() for e in primary_le.classes_]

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

        if pred_primary == true_primary:
            y_true_secondary.append(true_secondary)
            y_pred_secondary.append(pred_secondary)

    acc_p = accuracy_score(y_true_primary, y_pred_primary)
    prec_p, rec_p, f1_p, _ = precision_recall_fscore_support(y_true_primary, y_pred_primary, average="macro")
    cm_p = confusion_matrix(y_true_primary, y_pred_primary, labels=primary_le.classes_)

    acc_s = accuracy_score(y_true_secondary, y_pred_secondary)
    prec_s, rec_s, f1_s, _ = precision_recall_fscore_support(y_true_secondary, y_pred_secondary, average="macro")
    # Collect all unique labels from gold and predicted
    secondary_labels = sorted(list(set(y_true_secondary + y_pred_secondary)))
    cm_s = confusion_matrix(y_true_secondary, y_pred_secondary, labels=secondary_labels)


    count_both_correct = 0
    total = len(df)
    for idx, (true_p, pred_p) in enumerate(zip(y_true_primary, y_pred_primary)):
        if pred_p == true_p:
            row = df.iloc[idx]
            sentence = row['sentence']
            pred_p_, pred_s, _ = classify_text(
                sentence, tokenizer, roberta_model, t5_model,
                primary_head, secondary_heads, primary_le, secondary_les
            )
            if pred_p_ == true_p:
                true_s = row['emotion_label1'].lower()
                if pred_s == true_s:
                    count_both_correct += 1

    complete_model_accuracy = count_both_correct / total if total > 0 else 0

    plt.figure(figsize=(10, 8))
    ConfusionMatrixDisplay(cm_p, display_labels=primary_le.classes_).plot(cmap="Blues", xticks_rotation=45)
    plt.title("Primary Emotion Confusion Matrix")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 8))
    ConfusionMatrixDisplay(cm_s, display_labels=secondary_labels).plot(cmap="Oranges", xticks_rotation=45)
    plt.title("Secondary Emotion Confusion Matrix (Primary correct only)")
    plt.tight_layout()
    plt.show()

    print("\n--- PRIMARY EMOTION ---")
    print(f"Accuracy: {acc_p:.4f} | Precision: {prec_p:.4f} | Recall: {rec_p:.4f} | F1: {f1_p:.4f}")

    print("\n--- SECONDARY EMOTION (only utterances with correct primary) ---")
    print(f"Accuracy: {acc_s:.4f} | Precision: {prec_s:.4f} | Recall: {rec_s:.4f} | F1: {f1_s:.4f}")

    print(f"\nTotal utterances: {total} - Utterances with correct primary and secondary: {count_both_correct} - Full-model accuracy: {complete_model_accuracy:.4f}")

    ''' >>> UPDATED: per-group evaluation based on emotion_label1 (gold secondary label)
    POSITIVE = {'serenity', 'joy', 'ecstasy', 'acceptance', 'trust', 'admiration'}
    NEUTRAL = {'neutral', 'interest', 'anticipation', 'vigilance', 'distraction', 'pensiveness'}
    NEGATIVE = {'sadness', 'grief', 'disgust', 'loathing', 'boredom', 'fear', 'terror', 'anger', 'rage'}

    def group_accuracy(y_true, y_pred, group):
        indices = [i for i, true_label in enumerate(y_true) if true_label in group]
        if not indices:
            return 0.0
        correct = sum(1 for i in indices if y_true[i] == y_pred[i])
        return correct / len(indices)

    acc_pos = group_accuracy(y_true_secondary, y_pred_secondary, POSITIVE)
    acc_neu = group_accuracy(y_true_secondary, y_pred_secondary, NEUTRAL)
    acc_neg = group_accuracy(y_true_secondary, y_pred_secondary, NEGATIVE)

    print("\n--- ACCURACY PER EMOTIONAL GROUP (based on emotion_label1) ---")
    print(f"Positive: {acc_pos:.4f}")
    print(f"Neutral:  {acc_neu:.4f}")
    print(f"Negative: {acc_neg:.4f}")

    return {
        "primary": {"y_true": y_true_primary, "y_pred": y_pred_primary},
        "secondary": {"y_true": y_true_secondary, "y_pred": y_pred_secondary},
        "complete_model_accuracy": complete_model_accuracy,
        "group_accuracy": {
            "positive": acc_pos,
            "neutral": acc_neu,
            "negative": acc_neg
        }
    }'''

# ==================================================
# Main function
# ==================================================
def main():
    tokenizer, roberta_model, t5_model = load_models()
    primary_head, secondary_heads = load_heads()
    primary_le, secondary_les = load_label_encoders()

    df = pd.read_csv("Test_data.csv")

    valid_primary_emotions = [e.lower() for e in primary_le.classes_]
    df = df[df['emotion_label2'].str.lower().isin(valid_primary_emotions)]

    results = evaluate(
        df, tokenizer, roberta_model, t5_model, primary_head,
        secondary_heads, primary_le, secondary_les
    )

    return results

if __name__ == "__main__":
    main()

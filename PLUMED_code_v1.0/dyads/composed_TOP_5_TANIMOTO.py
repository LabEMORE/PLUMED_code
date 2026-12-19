import torch
import numpy as np
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
import faiss

# ==================================================
# Composed Emotions Dictionary
# ==================================================
composed_emotions = {
    "Love": ("joy", "trust"),
    "Submission": ("trust", "fear"),
    "Awe": ("fear", "surprise"),
    "Disapproval": ("surprise", "sadness"),
    "Remorse": ("sadness", "disgust"),
    "Contempt": ("disgust", "anger"),
    "Aggressiveness": ("anger", "anticipation"),
    "Optimism": ("anticipation", "joy")
}

# ==================================================
# 1. Load Models and Tokenizers
# ==================================================
def load_models():
    tokenizer_roberta = AutoTokenizer.from_pretrained("sentence-transformers/all-roberta-large-v1")
    model_roberta = AutoModel.from_pretrained("sentence-transformers/all-roberta-large-v1")
    tokenizer_roberta.model_max_length = 256
    t5_model = SentenceTransformer("sentence-transformers/sentence-t5-base")
    return tokenizer_roberta, model_roberta, t5_model

# ==================================================
# 2. Load Pre-trained Heads
# ==================================================
def load_heads():
    primary_head = AutoModelForSequenceClassification.from_pretrained("Models_9_finetuning/all-roberta-large-v1-finetuned")
    primary_head.eval()
    emotions = ['joy', 'sadness', 'fear', 'anger', 'surprise', 'disgust', 'trust', 'anticipation']
    secondary_heads = {}
    for emotion in emotions:
        head = AutoModelForSequenceClassification.from_pretrained(f"models_{emotion}/Sec_{emotion}-finetuned")
        head.eval()
        secondary_heads[emotion] = head
    return primary_head, secondary_heads

# ==================================================
# 3. Load Label Encoders
# ==================================================
def load_label_encoders():
    with open('label_encoder_classes.npy', 'rb') as f:
        emotion_label_encoder = LabelEncoder()
        emotion_label_encoder.classes_ = np.load(f, allow_pickle=True)

    emotions = ['joy', 'sadness', 'fear', 'anger', 'surprise', 'disgust', 'trust', 'anticipation']
    intensity_label_encoders = {}
    for emotion in emotions:
        with open(f'label_encoder_classes_{emotion}.npy', 'rb') as f:
            le = LabelEncoder()
            le.classes_ = np.load(f, allow_pickle=True)
            intensity_label_encoders[emotion] = le

    return emotion_label_encoder, intensity_label_encoders

# ==================================================
# 4. Preprocess Text
# ==================================================
def preprocess_text(text, tokenizer):
    encoding = tokenizer(text, padding='max_length', truncation=True, max_length=256, return_tensors='pt')
    return encoding['input_ids'], encoding['attention_mask']

# ==================================================
# 5. Embedding + Similarity
# ==================================================
def get_roberta_embedding(text, tokenizer, model):
    input_ids, attention_mask = preprocess_text(text, tokenizer)
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask)
        return output[0][:, 0, :].squeeze().cpu().numpy()

def compute_similarity(vec1, vec2):
    vec1 = vec1.astype('float32')
    vec2 = vec2.astype('float32')
    dot_product = np.dot(vec1, vec2)
    norm_a = np.sum(vec1 ** 2)
    norm_b = np.sum(vec2 ** 2)
    tanimoto = dot_product / (norm_a + norm_b - dot_product)
    return tanimoto

# ==================================================
# 6. Classification Function
# ==================================================
def classify_text(text, tokenizer, model, t5_model, primary_head, secondary_heads, emotion_label_encoder, intensity_label_encoders):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_ids, attention_mask = preprocess_text(text, tokenizer)
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    primary_head.to(device)

    with torch.no_grad():
        output = primary_head(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(output.logits, dim=-1)
        top5_probs, top5_preds = torch.topk(probs, 5, dim=-1)

    top5_emotions = [emotion_label_encoder.inverse_transform([p.item()])[0] for p in top5_preds.squeeze()]
    top5_probabilities = top5_probs.squeeze().cpu().numpy().tolist()  # Convert probabilities to list
    primary_emotion = top5_emotions[0]

    if primary_emotion == "neutral":
        print(f"Top-5 emotions and probabilities: {list(zip(top5_emotions, top5_probabilities))}")
        return "neutral", "neutral", None, top5_emotions, None, None, top5_probabilities

    secondary_head = secondary_heads[primary_emotion].to(device)
    with torch.no_grad():
        sec_out = secondary_head(input_ids=input_ids, attention_mask=attention_mask)
        sec_pred = torch.argmax(F.softmax(sec_out.logits, dim=-1), dim=-1).item()

    secondary_emotion = intensity_label_encoders[primary_emotion].inverse_transform([sec_pred])[0]

    text_t5_emb = t5_model.encode(text).astype('float32').reshape(1, -1)[0]
    valid_composed_emotions = []
    detected_composed_emotions = []
    checked = set()

    for i in range(len(top5_emotions)):
        for j in range(i + 1, len(top5_emotions)):
            e1, e2 = top5_emotions[i], top5_emotions[j]
            e1_prob, e2_prob = top5_probabilities[i], top5_probabilities[j]
            for composed, (a, b) in composed_emotions.items():
                if set((e1, e2)) == set((a, b)) and (e1, e2) not in checked:
                    # If only one composed emotion is possible, include it regardless of probabilities
                    possible_composed = [c for c in composed_emotions.keys() if set(composed_emotions[c]) <= set(top5_emotions)]
                    if len(possible_composed) == 1:
                        detected_composed_emotions.append(composed)
                    # If multiple composed emotions are possible, keep only pairs with both probabilities > 0.15
                    elif e1_prob > 0.15 and e2_prob > 0.15:
                        detected_composed_emotions.append(composed)
                    checked.add((e1, e2))

    # Compute similarity for detected composed emotions
    for composed in detected_composed_emotions:
        composed_emb = t5_model.encode(composed).astype('float32').reshape(1, -1)[0]
        sim = compute_similarity(text_t5_emb, composed_emb)
        if sim > 0.50:
            valid_composed_emotions.append((composed, sim))

    # If only one composed emotion was detected, keep it as the best (if similarity > 0.50)
    best_composed_emotion = valid_composed_emotions[0][0] if valid_composed_emotions else None
    best_composed_similarity = valid_composed_emotions[0][1] if valid_composed_emotions else None

    print(f"Top-5 emotions and probabilities: {list(zip(top5_emotions, top5_probabilities))}")
    return primary_emotion, secondary_emotion, best_composed_emotion, top5_emotions, best_composed_similarity, detected_composed_emotions, top5_probabilities

# ==================================================
# 7. Main Evaluation Script
# ==================================================
def main():
    tokenizer, roberta_model, t5_model = load_models()
    primary_head, secondary_heads = load_heads()
    emotion_label_encoder, intensity_label_encoders = load_label_encoders()

    df = pd.read_csv("Test_data.csv")
    valid_composed_emotions = list(composed_emotions.keys())
    df = df[df['emotion_label1'].str.lower().isin([e.lower() for e in valid_composed_emotions])]

    y_true = []
    y_pred = []
    results = []

    total_composed = 0
    detected_correctly = 0
    not_detected = 0

    for _, row in df.iterrows():
        text = row['sentence']
        gold_label = row['emotion_label1'].lower()
        total_composed += 1

        primary, secondary, composed, top5, sim, detected, top5_probs = classify_text(
            text, tokenizer, roberta_model, t5_model, primary_head, secondary_heads,
            emotion_label_encoder, intensity_label_encoders
        )

        if composed and composed.lower() == gold_label:
            detected_correctly += 1
            y_true.append(gold_label)
            y_pred.append(composed.lower())
        else:
            not_detected += 1

        results.append({
            "sentence": text,
            "gold_emotion": gold_label,
            "predicted_composed": composed,
            "top5_emotions": top5,
            "top5_probabilities": top5_probs,  # Add probabilities to results
            "composed_similarity": sim
        })

    print("\n--- FINAL EVALUATION ON COMPOSED EMOTIONS ---")
    print(f"Composed emotions in the dataset: {total_composed}")
    print(f"Composed emotions correctly detected: {detected_correctly}")
    print(f"Composed emotions present but NOT detected: {not_detected}")

    if detected_correctly > 0:
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
        print(f"Accuracy: {acc:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1-score: {f1:.4f}")

        pd.DataFrame(results).to_csv("composed_emotion_evaluation_top5_tanimoto.csv", index=False)
        pd.DataFrame([{'Accuracy': acc, 'Precision': precision, 'Recall': recall, 'F1-score': f1}]).to_csv("evaluation_metrics_composed_top5_tanimoto.csv", index=False)

        cm = confusion_matrix(y_true, y_pred, labels=sorted(set(y_true + y_pred)))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(set(y_true + y_pred)))
        disp.plot(cmap=plt.cm.Blues)
        plt.title("Confusion Matrix - Composed Emotions")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('confusion_matrix_composed_emotions_tanimoto.png')  # Save instead of plt.show()
    else:
        print("No composed emotion correctly classified.")

    return results

if __name__ == "__main__":
    results = main()
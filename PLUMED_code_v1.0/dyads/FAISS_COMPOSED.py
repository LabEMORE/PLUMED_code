import torch
import numpy as np
import pandas as pd
import faiss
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
from scipy.spatial.distance import cosine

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
    return 1 - cosine(vec1, vec2)

# ==================================================
# 6. Build FAISS Index for Composed Emotions
# ==================================================
def build_faiss_index(t5_model):
    composed_labels = list(composed_emotions.keys())
    embeddings = np.array([t5_model.encode(label) for label in composed_labels]).astype('float32')
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, composed_labels, embeddings

# ==================================================
# 7. Classification Function
# ==================================================
def classify_text(text, tokenizer, model, t5_model, primary_head, secondary_heads, emotion_label_encoder, intensity_label_encoders, faiss_index, composed_labels, composed_embs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_ids, attention_mask = preprocess_text(text, tokenizer)
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    primary_head.to(device)

    with torch.no_grad():
        output = primary_head(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(output.logits, dim=-1)
        top5_probs, top5_preds = torch.topk(probs, 5, dim=-1)

    top5_emotions = [emotion_label_encoder.inverse_transform([p.item()])[0] for p in top5_preds.squeeze()]
    primary_emotion = top5_emotions[0]

    if primary_emotion == "neutral":
        return "neutral", "neutral", None, top5_emotions, None, None

    # Secondary emotion
    secondary_head = secondary_heads[primary_emotion].to(device)
    with torch.no_grad():
        sec_out = secondary_head(input_ids=input_ids, attention_mask=attention_mask)
        sec_pred = torch.argmax(F.softmax(sec_out.logits, dim=-1), dim=-1).item()
    secondary_emotion = intensity_label_encoders[primary_emotion].inverse_transform([sec_pred])[0]

    # Similarity
    roberta_text_emb = get_roberta_embedding(text, tokenizer, model)
    roberta_intensity_emb = get_roberta_embedding(secondary_emotion, tokenizer, model)
    intensity_similarity = compute_similarity(roberta_text_emb, roberta_intensity_emb)

    # FAISS Search
    text_t5_emb = np.array([t5_model.encode(text)]).astype('float32')
    distances, indices = faiss_index.search(text_t5_emb, 1)
    best_index = indices[0][0]
    best_composed_emotion = composed_labels[best_index]
    best_composed_similarity = 1 - distances[0][0]

    valid_combo = set(top5_emotions)
    expected_combo = set(composed_emotions[best_composed_emotion])

    detected = [best_composed_emotion] if expected_combo.issubset(valid_combo) else []

    if not detected:
        best_composed_emotion = None
        best_composed_similarity = None

    return primary_emotion, secondary_emotion, best_composed_emotion, top5_emotions, best_composed_similarity, detected

# ==================================================
# 8. Main Evaluation Script
# ==================================================
def main():
    tokenizer, roberta_model, t5_model = load_models()
    primary_head, secondary_heads = load_heads()
    emotion_label_encoder, intensity_label_encoders = load_label_encoders()
    faiss_index, composed_labels, composed_embs = build_faiss_index(t5_model)

    df = pd.read_csv("Test_data.csv")
    valid_composed_emotions = list(composed_emotions.keys())
    df = df[df['emotion_label1'].str.lower().isin([e.lower() for e in valid_composed_emotions])]

    y_true, y_pred, results = [], [], []
    total_composed = detected_correctly = not_detected = 0

    for _, row in df.iterrows():
        text = row['sentence']
        gold_label = row['emotion_label1'].lower()
        total_composed += 1

        primary, secondary, composed, top5, sim, detected = classify_text(
            text, tokenizer, roberta_model, t5_model, primary_head, secondary_heads,
            emotion_label_encoder, intensity_label_encoders,
            faiss_index, composed_labels, composed_embs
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

        pd.DataFrame(results).to_csv("composed_emotion_evaluation_faiss.csv", index=False)
        print("\nResults saved to 'composed_emotion_evaluation_faiss.csv'")

        metrics = {'Accuracy': acc, 'Precision': precision, 'Recall': recall, 'F1-score': f1}
        pd.DataFrame([metrics]).to_csv("evaluation_metrics_composed_faiss.csv", index=False)
        print("Metrics saved to 'evaluation_metrics_composed_faiss.csv'")

        labels_present = sorted(list(set(y_true) | set(y_pred)))
        cm = confusion_matrix(y_true, y_pred, labels=labels_present)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_present)
        disp.plot(cmap=plt.cm.Blues)
        plt.title("Confusion Matrix - Composed Emotions (FAISS)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    else:
        print("No composed emotion correctly classified.")

    return results

if __name__ == "__main__":
    results = main()

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer

# ============================
# Preprocess
# ============================
def preprocess_text(text, tokenizer):
    encoded = tokenizer(
        text,
        padding='max_length',
        truncation=True,
        return_tensors="pt",
        max_length=256
    )
    return encoded["input_ids"], encoded["attention_mask"]

# ============================
# Load Everything
# ============================
def load_all_models():
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-roberta-large-v1")
    roberta = AutoModel.from_pretrained("sentence-transformers/all-roberta-large-v1")
    tokenizer.model_max_length = 256
    t5 = SentenceTransformer("sentence-transformers/sentence-t5-base")  # for similarity

    primary_head = AutoModelForSequenceClassification.from_pretrained("Models_9_finetuning/all-roberta-large-v1-finetuned")
    primary_head.eval()

    emotions = ['joy', 'sadness', 'fear', 'anger', 'surprise', 'disgust', 'trust', 'anticipation']
    secondary_heads = {
        emo: AutoModelForSequenceClassification.from_pretrained(f"models_{emo}/Sec_{emo}-finetuned").eval()
        for emo in emotions
    }

    with open("label_encoder_classes.npy", "rb") as f:
        le_primary = LabelEncoder()
        le_primary.classes_ = np.load(f, allow_pickle=True)

    le_secondary = {}
    for emo in emotions:
        with open(f"label_encoder_classes_{emo}.npy", "rb") as f:
            le = LabelEncoder()
            le.classes_ = np.load(f, allow_pickle=True)
            le_secondary[emo] = le

    return tokenizer, roberta, t5, primary_head, secondary_heads, le_primary, le_secondary

# ============================
# Composed Emotions Dictionary
# ============================
composed_emotions = {
    "love": ("joy", "trust"),
    "submission": ("trust", "fear"),
    "awe": ("fear", "surprise"),
    "disapproval": ("surprise", "sadness"),
    "remorse": ("sadness", "disgust"),
    "contempt": ("disgust", "anger"),
    "aggressiveness": ("anger", "anticipation"),
    "optimism": ("anticipation", "joy")
}

# ============================
# Similarity
# ============================
def compute_similarity(vec1, vec2):
    vec1, vec2 = np.array(vec1), np.array(vec2)
    return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

# ============================
# Classification + Composed
# ============================
def classify_text(text, tokenizer, roberta, t5, primary_head, secondary_heads, le_primary, le_secondary):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    primary_head.to(device)
    input_ids, attention_mask = preprocess_text(text, tokenizer)
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)

    # --- Primary head classification with the RoBERTa-based model ---
    with torch.no_grad():
        out = primary_head(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(out.logits, dim=-1)
        top3_probs, top3_preds = torch.topk(probs, 3, dim=-1)

    top3_emotions = [le_primary.inverse_transform([i.item()])[0].lower() for i in top3_preds.squeeze()]
    primary_emotion = top3_emotions[0]

    if primary_emotion == "neutral":
        return "neutral", "neutral", None, top3_emotions, None, []

    # --- Secondary Head Classification ---
    secondary_head = secondary_heads[primary_emotion].to(device)
    with torch.no_grad():
        sec_out = secondary_head(input_ids=input_ids, attention_mask=attention_mask)
        sec_pred = torch.argmax(F.softmax(sec_out.logits, dim=-1), dim=-1).item()
    secondary_emotion = le_secondary[primary_emotion].inverse_transform([sec_pred])[0].lower()

    # --- Composed emotion detection with Sentence-T5 embeddings and similarity ---
    best_composed = None
    best_sim = 0
    emb_text = t5.encode(text)  # utterance embedding with T5

    for comp, (x, y) in composed_emotions.items():
        if x in top3_emotions and y in top3_emotions:
            emb_comp = t5.encode(comp)  # composed-emotion embedding with T5
            sim = compute_similarity(emb_text, emb_comp)
            if sim > 0.75:
                best_composed = comp
                best_sim = sim
                break  # Stop at the first valid match

    return primary_emotion, secondary_emotion, best_composed, top3_emotions, best_sim, []

# ============================
# Interactive Main
# ============================
def main():
    tokenizer, roberta, t5, primary_head, secondary_heads, le_primary, le_secondary = load_all_models()

    while True:
        text = input("\nEnter a sentence ('exit' to quit): ").strip()
        if text.lower() == "exit":
            break
        if not text:
            print("Empty sentence!")
            continue

        primary, secondary, composed, top3, sim, _ = classify_text(
            text, tokenizer, roberta, t5, primary_head, secondary_heads,
            le_primary, le_secondary
        )

        print(f"\nTop 3 emotions: {top3}")
        print(f"Primary emotion: {primary}")
        print(f"Secondary emotion: {secondary}")

        if composed:
            print(f"Composed emotion detected: {composed} (similarity {sim:.4f})")
        else:
            print("No composed emotion detected.")

if __name__ == "__main__":
    main()

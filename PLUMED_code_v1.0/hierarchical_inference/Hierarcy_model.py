import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder
import numpy as np
from scipy.spatial.distance import cosine

# ======================================
# Composed Emotions Dictionary (English)
# ======================================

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

# ======================================
# Unified Model class (same as before)
# ======================================

import torch.nn as nn

class UnifiedHierarchicalEmotionModel(nn.Module):
    def __init__(self, base_model_name, num_primary_classes, secondary_class_counts):
        super().__init__()
        self.base_model = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.base_model.config.hidden_size
        self.primary_head = nn.Linear(hidden_size, num_primary_classes)
        self.secondary_heads = nn.ModuleDict({
            emotion: nn.Linear(hidden_size, n_classes)
            for emotion, n_classes in secondary_class_counts.items()
        })

    def forward(self, input_ids, attention_mask, secondary_target=None):
        base_output = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = base_output.last_hidden_state[:, 0, :]
        primary_logits = self.primary_head(cls_embedding)
        secondary_logits = None
        if secondary_target is not None and secondary_target in self.secondary_heads:
            secondary_logits = self.secondary_heads[secondary_target](cls_embedding)
        return primary_logits, secondary_logits

# ======================================
# Helper functions (load encoders, preprocess, embeddings, similarity)
# ======================================

def load_label_encoders():
    with open('label_encoder_classes.npy', 'rb') as f:
        emotion_label_encoder = LabelEncoder()
        emotion_label_encoder.classes_ = np.load(f, allow_pickle=True)
    intensity_label_encoders = {}
    for emotion in ['joy', 'sadness', 'fear', 'anger', 'surprise', 'disgust', 'trust', 'anticipation']:
        with open(f'label_encoder_classes_{emotion}.npy', 'rb') as f:
            le = LabelEncoder()
            le.classes_ = np.load(f, allow_pickle=True)
            intensity_label_encoders[emotion] = le
    return emotion_label_encoder, intensity_label_encoders

def preprocess_text(text, tokenizer):
    encoding = tokenizer(text, padding='max_length', truncation=True, max_length=256, return_tensors='pt')
    return encoding['input_ids'], encoding['attention_mask']

def get_roberta_embedding(text, tokenizer, model):
    input_ids, attention_mask = preprocess_text(text, tokenizer)
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state[:, 0, :].squeeze().cpu().numpy()

def compute_similarity(vec1, vec2):
    return 1 - cosine(vec1, vec2)

# ======================================
# Prediction function using loaded model
# ======================================

def classify_text_loaded(text, tokenizer, roberta_model, t5_model, unified_model,
                        emotion_label_encoder, intensity_label_encoders):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unified_model.to(device)
    unified_model.eval()

    input_ids, attention_mask = preprocess_text(text, tokenizer)
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)

    with torch.no_grad():
        primary_logits, _ = unified_model(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(primary_logits, dim=-1)
        top3_probs, top3_preds = torch.topk(probs, 3, dim=-1)

    top3_emotions = [emotion_label_encoder.inverse_transform([p.item()])[0] for p in top3_preds.squeeze()]
    primary_emotion = top3_emotions[0]

    if primary_emotion == "neutral":
        return "neutral", "neutral", None, top3_emotions, None, None

    with torch.no_grad():
        _, secondary_logits = unified_model(input_ids=input_ids, attention_mask=attention_mask, secondary_target=primary_emotion)
        sec_pred = torch.argmax(F.softmax(secondary_logits, dim=-1), dim=-1).item()

    secondary_emotion = intensity_label_encoders[primary_emotion].inverse_transform([sec_pred])[0]

    roberta_text_emb = get_roberta_embedding(text, tokenizer, roberta_model)
    roberta_intensity_emb = get_roberta_embedding(secondary_emotion, tokenizer, roberta_model)
    intensity_similarity = compute_similarity(roberta_text_emb, roberta_intensity_emb)

    text_t5_emb = t5_model.encode(text)
    best_composed_emotion = None
    best_composed_similarity = 0
    detected_composed_emotions = []
    checked = set()

    for i in range(len(top3_emotions)):
        for j in range(i + 1, len(top3_emotions)):
            e1, e2 = top3_emotions[i], top3_emotions[j]
            for composed, (a, b) in composed_emotions.items():
                if set((e1, e2)) == set((a, b)) and (e1, e2) not in checked and (e2, e1) not in checked:
                    detected_composed_emotions.append(composed)
                    composed_emb = t5_model.encode(composed)
                    comp_sim = compute_similarity(text_t5_emb, composed_emb)
                    if comp_sim > 0.75 and comp_sim > intensity_similarity:
                        best_composed_emotion = composed
                        best_composed_similarity = comp_sim
                    checked.add((e1, e2))

    return primary_emotion, secondary_emotion, best_composed_emotion, top3_emotions, best_composed_similarity, detected_composed_emotions

# ======================================
# Load and predict example usage
# ======================================

def run_prediction():
    base_model_name = "sentence-transformers/all-roberta-large-v1"

    # Load tokenizer and models
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    roberta_model = AutoModel.from_pretrained(base_model_name)
    tokenizer.model_max_length = 256
    t5_model = SentenceTransformer("sentence-transformers/sentence-t5-base")

    # Load label encoders
    emotion_label_encoder, intensity_label_encoders = load_label_encoders()
    secondary_class_counts = {emotion: len(le.classes_) for emotion, le in intensity_label_encoders.items()}

    # Load unified model weights
    unified_model_path = "unified_emotion_model.pth"
    unified_model = UnifiedHierarchicalEmotionModel(
        base_model_name=base_model_name,
        num_primary_classes=len(emotion_label_encoder.classes_),
        secondary_class_counts=secondary_class_counts
    )
    unified_model.load_state_dict(torch.load(unified_model_path, map_location=torch.device('cpu')))

    # Example sentence
    text = "I am feeling very joyful and optimistic today!"

    # Classify
    primary, secondary, composed, top3, sim, detected = classify_text_loaded(
        text, tokenizer, roberta_model, t5_model, unified_model,
        emotion_label_encoder, intensity_label_encoders
    )

    print(f"Input text: {text}")
    print(f"Top 3 Emotions: {top3}")
    print(f"Primary Emotion: {primary}")
    print(f"Secondary Emotion: {secondary}")
    if composed:
        print(f"Confirmed Composed Emotion: {composed} (similarity: {sim:.4f})")
    else:
        print("No composed emotion confirmed.")
    if detected:
        print("Detected composed emotions:", ", ".join(detected))

if __name__ == "__main__":
    run_prediction()

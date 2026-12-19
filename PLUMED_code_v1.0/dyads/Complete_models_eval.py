import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import faiss

# Composed Emotions Dictionary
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

def preprocess_text(text, tokenizer):
    encoded = tokenizer(
        text,
        padding='max_length',
        truncation=True,
        return_tensors="pt",
        max_length=256
    )
    return encoded["input_ids"], encoded["attention_mask"]

def load_models():
    print("Loading models...")
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-roberta-large-v1")
    roberta_model = AutoModel.from_pretrained("sentence-transformers/all-roberta-large-v1")
    tokenizer.model_max_length = 256
    t5_model = SentenceTransformer("sentence-transformers/sentence-t5-base")
    print("Models loaded.")
    return tokenizer, roberta_model, t5_model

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

def get_roberta_embedding(text, tokenizer, model):
    input_ids, attention_mask = preprocess_text(text, tokenizer)
    with torch.no_grad():
        output = model(input_ids=input_ids, attention_mask=attention_mask)
        return output[0][:, 0, :].squeeze().cpu().numpy()

def compute_similarity(vec1, vec2):
    vec1 = vec1.astype('float32').reshape(1, -1)
    vec2 = vec2.astype('float32').reshape(1, -1)
    faiss.normalize_L2(vec1)
    faiss.normalize_L2(vec2)
    index = faiss.IndexFlatIP(vec1.shape[1])
    index.add(vec2)
    D, I = index.search(vec1, 1)
    return D[0][0]

def classify_text(text, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les, similarity_threshold=0.65):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_ids, attention_mask = preprocess_text(text, tokenizer)
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    primary_head.to(device)

    # Primary emotion classification
    with torch.no_grad():
        output = primary_head(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(output.logits, dim=-1)
        top3_probs, top3_preds = torch.topk(probs, 3, dim=-1)
        top5_probs, top5_preds = torch.topk(probs, 5, dim=-1)

    top3_emotions = [primary_le.inverse_transform([i.item()])[0].lower() for i in top3_preds.squeeze()]
    top5_emotions = [primary_le.inverse_transform([p.item()])[0].lower() for p in top5_preds.squeeze()]
    top5_probabilities = top5_probs.squeeze().cpu().numpy().tolist()
    primary_emotion = top3_emotions[0]

    if primary_emotion == "neutral":
        print(f"Text: {text}")
        print(f"Top-5 emotions and probabilities: {list(zip(top5_emotions, top5_probabilities))}")
        return "neutral", "neutral", None, top3_emotions, None, None, top5_probabilities

    # Secondary emotion classification
    secondary_head = secondary_heads[primary_emotion].to(device)
    with torch.no_grad():
        sec_out = secondary_head(input_ids=input_ids, attention_mask=attention_mask)
        sec_pred = torch.argmax(F.softmax(sec_out.logits, dim=-1), dim=-1).item()

    secondary_emotion = secondary_les[primary_emotion].inverse_transform([sec_pred])[0].lower()

    # Composed emotions detection
    text_t5_emb = t5_model.encode(text).astype('float32').reshape(1, -1)
    faiss.normalize_L2(text_t5_emb)

    detected_composed_emotions = []
    checked = set()

    # Check top-5 emotions for composed emotions
    limit = min(len(top5_emotions), 5)  # Ensure we don't exceed available emotions
    for i in range(limit):
        for j in range(i + 1, limit):
            e1, e2 = top5_emotions[i], top5_emotions[j]
            for composed, (a, b) in composed_emotions.items():
                if set((e1, e2)) == set((a, b)) and (e1, e2) not in checked:
                    detected_composed_emotions.append(composed)
                    checked.add((e1, e2))

    valid_composed_emotions = []

    # Case 1: No composed emotions in top-5
    if not detected_composed_emotions:
        best_composed_emotion, best_composed_similarity = None, None
        print(f"Text: {text}")
        print(f"Top-5 emotions and probabilities: {list(zip(top5_emotions, top5_probabilities))}")
        print(f"Detected composed emotions: {detected_composed_emotions}")
        print(f"Valid composed emotion: {best_composed_emotion} (similarity: {best_composed_similarity})")
        return primary_emotion, secondary_emotion, best_composed_emotion, top3_emotions, best_composed_similarity, detected_composed_emotions, top5_probabilities

    # Case 2: Only one composed emotion detected in top-5
    if len(detected_composed_emotions) == 1:
        composed = detected_composed_emotions[0]
        composed_emb = t5_model.encode(composed).astype('float32').reshape(1, -1)
        faiss.normalize_L2(composed_emb)
        sim = compute_similarity(text_t5_emb, composed_emb)
        if sim > similarity_threshold:
            valid_composed_emotions.append((composed, sim))
            print(f"Detected composed emotion: {composed} with similarity {sim:.4f}")

    # Case 3: Multiple composed emotions detected in top-5
    elif len(detected_composed_emotions) > 1:
        top3_detected_composed = []
        checked = set()
        limit_top3 = min(len(top3_emotions), 3)  # Ensure we don't exceed available emotions
        for i in range(limit_top3):
            for j in range(i + 1, limit_top3):
                e1, e2 = top3_emotions[i], top3_emotions[j]
                for composed, (a, b) in composed_emotions.items():
                    if set((e1, e2)) == set((a, b)) and (e1, e2) not in checked:
                        top3_detected_composed.append(composed)
                        checked.add((e1, e2))

        # Compute similarity for composed emotions in top-3
        for composed in top3_detected_composed:
            composed_emb = t5_model.encode(composed).astype('float32').reshape(1, -1)
            faiss.normalize_L2(composed_emb)
            sim = compute_similarity(text_t5_emb, composed_emb)
            if sim > similarity_threshold:
                valid_composed_emotions.append((composed, sim))
                print(f"Detected composed emotion: {composed} with similarity {sim:.4f}")

    # Select the best composed emotion (highest similarity)
    if valid_composed_emotions:
        valid_composed_emotions.sort(key=lambda x: x[1], reverse=True)
        best_composed_emotion, best_composed_similarity = valid_composed_emotions[0]
    else:
        best_composed_emotion, best_composed_similarity = None, None

    print(f"Text: {text}")
    print(f"Top-5 emotions and probabilities: {list(zip(top5_emotions, top5_probabilities))}")
    print(f"Detected composed emotions: {detected_composed_emotions}")
    print(f"Valid composed emotion: {best_composed_emotion} (similarity: {best_composed_similarity})")
    return primary_emotion, secondary_emotion, best_composed_emotion, top3_emotions, best_composed_similarity, detected_composed_emotions, top5_probabilities

def evaluate(df, df1, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les, similarity_threshold=0.65):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    primary_head.to(device)
    for h in secondary_heads.values():
        h.to(device)

    y_true_primary, y_pred_primary = [], []
    y_true_secondary, y_pred_secondary = [], []
    y_true_composed, y_pred_composed = [], []
    results_composed = []

    valid_composed_emotions = [e.lower() for e in composed_emotions.keys()]

    # Filter df1 to include only rows with valid composed emotions in emotion_label1
    df1['emotion_label1'] = df1['emotion_label1'].str.lower()
    df1 = df1[df1['emotion_label1'].isin(valid_composed_emotions)]

    total_composed = len(df1)
    detected_correctly = 0
    not_detected = 0

    print(f"Total sentences with composed emotions in df1: {total_composed}")

    # Evaluate primary and secondary emotions using df
    for _, row in df.iterrows():
        sentence = row['sentence']
        true_primary = row['emotion_label2'].lower()
        true_secondary = row['emotion_label1'].lower()

        pred_primary, pred_secondary, _, top3_emotions, _, _, top5_probabilities = classify_text(
            sentence, tokenizer, roberta_model, t5_model,
            primary_head, secondary_heads, primary_le, secondary_les,
            similarity_threshold
        )

        y_true_primary.append(true_primary)
        y_pred_primary.append(pred_primary)

        if pred_primary == true_primary:
            y_true_secondary.append(true_secondary)
            y_pred_secondary.append(pred_secondary)

    # Evaluate composed emotions using df1
    for _, row in df1.iterrows():
        sentence = row['sentence']
        true_composed = row['emotion_label1'].lower()

        _, _, pred_composed, top3_emotions, composed_similarity, detected_composed, top5_probabilities = classify_text(
            sentence, tokenizer, roberta_model, t5_model,
            primary_head, secondary_heads, primary_le, secondary_les,
            similarity_threshold
        )

        pred_composed_lower = pred_composed.lower() if pred_composed else "none"
        y_true_composed.append(true_composed)
        y_pred_composed.append(pred_composed_lower)

        # Count correct and incorrect detections
        if pred_composed_lower == true_composed:
            detected_correctly += 1
        else:
            not_detected += 1

        results_composed.append({
            "sentence": sentence,
            "gold_emotion": true_composed,
            "predicted_composed": pred_composed_lower,
            "top3_emotions": top3_emotions,
            "top5_probabilities": top5_probabilities,
            "composed_similarity": composed_similarity
        })

    # Primary emotion metrics
    acc_p = accuracy_score(y_true_primary, y_pred_primary)
    prec_p, rec_p, f1_p, _ = precision_recall_fscore_support(y_true_primary, y_pred_primary, average="macro")
    cm_p = confusion_matrix(y_true_primary, y_pred_primary, labels=primary_le.classes_)

    # Secondary emotion metrics
    acc_s = accuracy_score(y_true_secondary, y_pred_secondary) if y_true_secondary else 0
    prec_s, rec_s, f1_s = (0, 0, 0) if not y_true_secondary else precision_recall_fscore_support(y_true_secondary, y_pred_secondary, average="macro")[:3]
    secondary_labels = sorted(list(set(y_true_secondary + y_pred_secondary))) if y_true_secondary else []
    cm_s = confusion_matrix(y_true_secondary, y_pred_secondary, labels=secondary_labels) if y_true_secondary else np.array([])

    # Complete model accuracy
    count_both_correct = 0
    total = len(df)
    for idx, (true_p, pred_p) in enumerate(zip(y_true_primary, y_pred_primary)):
        if pred_p == true_p:
            row = df.iloc[idx]
            sentence = row['sentence']
            pred_p_, pred_s, _, _, _, _, _ = classify_text(
                sentence, tokenizer, roberta_model, t5_model,
                primary_head, secondary_heads, primary_le, secondary_les,
                similarity_threshold
            )
            if pred_p_ == true_p:
                true_s = row['emotion_label1'].lower()
                if pred_s == true_s:
                    count_both_correct += 1

    complete_model_accuracy = count_both_correct / total if total > 0 else 0

    # Plot confusion matrices
    plt.figure(figsize=(10, 8))
    ConfusionMatrixDisplay(cm_p, display_labels=primary_le.classes_).plot(cmap="Blues", xticks_rotation=45)
    plt.title("Primary Emotion Confusion Matrix (final)")
    plt.tight_layout()
    plt.savefig('primary_emotion_confusion_matrix_finale.png')
    plt.close()

    if cm_s.size > 0:
        plt.figure(figsize=(10, 8))
        ConfusionMatrixDisplay(cm_s, display_labels=secondary_labels).plot(cmap="Oranges", xticks_rotation=45)
        plt.title("Secondary Emotion Confusion Matrix (final, primary correct only)")
        plt.tight_layout()
        plt.savefig('secondary_emotion_confusion_matrix_finale.png')
        plt.close()

    # Composed emotions metrics
    if y_true_composed:
        valid_labels = sorted(set(y_true_composed + [c for c in y_pred_composed if c]))
        cm_composed = confusion_matrix(y_true_composed, y_pred_composed, labels=valid_labels)
        plt.figure(figsize=(10, 8))
        ConfusionMatrixDisplay(cm_composed, display_labels=valid_labels).plot(cmap="Greens", xticks_rotation=45)
        plt.title(f"Composed Emotion Confusion Matrix (final, sim={similarity_threshold})")
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_composed_emotions_sim{similarity_threshold}_finale.png')
        plt.close()

        acc_composed = accuracy_score(y_true_composed, y_pred_composed)
        prec_composed, rec_composed, f1_composed, _ = precision_recall_fscore_support(y_true_composed, y_pred_composed, average="macro")

        pd.DataFrame(results_composed).to_csv(f"composed_emotion_evaluation_sim{similarity_threshold}_finale.csv", index=False)
        pd.DataFrame([{
            'Accuracy': acc_composed,
            'Precision': prec_composed,
            'Recall': rec_composed,
            'F1-score': f1_composed,
            'Total Composed': total_composed,
            'Detected Correctly': detected_correctly,
            'Not Detected': not_detected,
            'Similarity_Threshold': similarity_threshold
        }]).to_csv(f"evaluation_metrics_composed_sim{similarity_threshold}_finale.csv", index=False)

    # Print evaluation results
    print("\n--- PRIMARY EMOTION ---")
    print(f"Accuracy: {acc_p:.4f} | Precision: {prec_p:.4f} | Recall: {rec_p:.4f} | F1: {f1_p:.4f}")

    print("\n--- SECONDARY EMOTION (Primary Correct Only) ---")
    print(f"Accuracy: {acc_s:.4f} | Precision: {prec_s:.4f} | Recall: {rec_s:.4f} | F1: {f1_s:.4f}")

    print(f"\nTotal Sentences: {total} - Sentences with Correct Primary and Secondary: {count_both_correct} - Complete Model Accuracy: {complete_model_accuracy:.4f}")

    print(f"\n--- COMPOSED EMOTIONS EVALUATION (Similarity Threshold={similarity_threshold}) ---")
    print(f"Total Composed Emotions in df1: {total_composed}")
    print(f"Correctly Detected Composed Emotions: {detected_correctly}")
    print(f"Composed Emotions Present but Not Detected: {not_detected}")
    if y_true_composed:
        print(f"Accuracy: {acc_composed:.4f} | Precision: {prec_composed:.4f} | Recall: {rec_composed:.4f} | F1-score: {f1_composed:.4f}")
    else:
        print("No composed emotions correctly classified.")

    return {
        "primary": {"y_true": y_true_primary, "y_pred": y_pred_primary},
        "secondary": {"y_true": y_true_secondary, "y_pred": y_pred_secondary},
        "composed": {"y_true": y_true_composed, "y_pred": y_pred_composed},
        "complete_model_accuracy": complete_model_accuracy,
        "composed_metrics": {
            "total": total_composed,
            "detected_correctly": detected_correctly,
            "not_detected": not_detected,
            "accuracy": acc_composed if y_true_composed else 0,
            "precision": prec_composed if y_true_composed else 0,
            "recall": rec_composed if y_true_composed else 0,
            "f1_score": f1_composed if y_true_composed else 0,
            "similarity_threshold": similarity_threshold
        }
    }

def main():
    tokenizer, roberta_model, t5_model = load_models()
    primary_head, secondary_heads = load_heads()
    primary_le, secondary_les = load_label_encoders()

    # Load the dataset and create two separate DataFrames
    dataset = pd.read_csv("Test_data.csv")
    df = dataset.copy()  # For primary and secondary emotions
    df1 = dataset.copy()  # For composed emotions

    valid_primary_emotions = [e.lower() for e in primary_le.classes_]
    valid_composed_emotions = [e.lower() for e in composed_emotions.keys()]

    # Filter df for valid primary emotions in emotion_label2
    df = df[df['emotion_label2'].str.lower().isin(valid_primary_emotions)]

    # Filter df1 for valid composed emotions in emotion_label1
    df1 = df1[df1['emotion_label1'].str.lower().isin(valid_composed_emotions)]

    # Debug: Print dataset info
    print(f"Size of df (primary/secondary): {len(df)}")
    print(f"emotion_label2 values (primary):\n{df['emotion_label2'].value_counts()}")
    print(f"emotion_label1 values (secondary):\n{df['emotion_label1'].value_counts()}")
    print(f"Size of df1 (composed): {len(df1)}")
    print(f"emotion_label1 values (composed):\n{df1['emotion_label1'].value_counts()}")

    # Evaluate with similarity threshold of 0.65
    results = evaluate(
        df, df1, tokenizer, roberta_model, t5_model, primary_head,
        secondary_heads, primary_le, secondary_les,
        similarity_threshold=0.65
    )

    return results

if __name__ == "__main__":
    main()
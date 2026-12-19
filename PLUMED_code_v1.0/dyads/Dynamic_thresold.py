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

def classify_text(text, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les, similarity_threshold, prob_threshold, remaining_prob_threshold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_ids, attention_mask = preprocess_text(text, tokenizer)
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    primary_head.to(device)

    # Primary emotion classification (needed for composed emotion detection)
    with torch.no_grad():
        output = primary_head(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(output.logits, dim=-1)
        top3_probs, top3_preds = torch.topk(probs, 3, dim=-1)
        top5_probs, top5_preds = torch.topk(probs, 5, dim=-1)

    top3_emotions = [primary_le.inverse_transform([i.item()])[0].lower() for i in top3_preds.squeeze()]
    top5_emotions = [primary_le.inverse_transform([p.item()])[0].lower() for p in top5_preds.squeeze()]
    top3_probabilities = top3_probs.squeeze().cpu().numpy().tolist()
    top5_probabilities = top5_probs.squeeze().cpu().numpy().tolist()
    primary_emotion = top3_emotions[0]

    if primary_emotion == "neutral":
        print(f"Text: {text}")
        print(f"Top-5 emotions and probabilities: {list(zip(top5_emotions, top5_probabilities))}")
        return None, top3_emotions, None, None, top5_probabilities

    # Composed emotions detection
    text_t5_emb = t5_model.encode(text).astype('float32').reshape(1, -1)
    faiss.normalize_L2(text_t5_emb)

    detected_composed_emotions = []
    checked = set()

    # Check top-5 emotions for composed emotions
    for i in range(len(top5_emotions)):
        for j in range(i + 1, len(top5_emotions)):
            e1, e2 = top5_emotions[i], top5_emotions[j]
            for composed, (a, b) in composed_emotions.items():
                if set((e1, e2)) == set((a, b)) and (e1, e2) not in checked:
                    detected_composed_emotions.append(composed)
                    checked.add((e1, e2))

    valid_composed_emotions = []

    # Calculate remaining probability after primary emotion
    remaining_prob = 1.0 - top3_probabilities[0]
    # Threshold for second and third emotions (5%, 10%, 15% of remaining probability)
    min_prob = remaining_prob * remaining_prob_threshold

    # Filter top-3 emotions based on remaining probability threshold
    valid_top3_emotions = [top3_emotions[0]]  # Always include primary emotion
    # Check second and third emotions
    for i in range(1, 3):
        if top3_probabilities[i] >= min_prob:
            valid_top3_emotions.append(top3_emotions[i])

    # Case 1: No composed emotions in top-5
    if not detected_composed_emotions:
        best_composed_emotion, best_composed_similarity = None, None
        print(f"Text: {text}")
        print(f"Top-5 emotions and probabilities: {list(zip(top5_emotions, top5_probabilities))}")
        print(f"Detected composed emotions: {detected_composed_emotions}")
        print(f"Valid composed emotion: {best_composed_emotion} (similarity: {best_composed_similarity})")
        return best_composed_emotion, top3_emotions, best_composed_similarity, detected_composed_emotions, top5_probabilities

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
        # Check if top-3 probabilities (second and third) are above prob_threshold and remaining_prob_threshold
        if all(prob > prob_threshold for prob in top3_probabilities[1:]) and len(valid_top3_emotions) == 3:
            top3_detected_composed = []
            checked = set()
            for i in range(len(valid_top3_emotions)):
                for j in range(i + 1, len(valid_top3_emotions)):
                    e1, e2 = valid_top3_emotions[i], valid_top3_emotions[j]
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
        else:
            print(f"Top-3 probabilities {top3_probabilities[1:]} below threshold {prob_threshold} or remaining prob threshold {min_prob}, skipping top-3 composed emotion check.")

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
    return best_composed_emotion, top3_emotions, best_composed_similarity, detected_composed_emotions, top5_probabilities

def evaluate(df1, tokenizer, roberta_model, t5_model, primary_head, secondary_heads, primary_le, secondary_les, similarity_threshold, prob_threshold, remaining_prob_threshold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    primary_head.to(device)
    for h in secondary_heads.values():
        h.to(device)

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

    # Evaluate composed emotions using df1
    for _, row in df1.iterrows():
        sentence = row['sentence']
        true_composed = row['emotion_label1'].lower()

        pred_composed, top3_emotions, composed_similarity, detected_composed, top5_probabilities = classify_text(
            sentence, tokenizer, roberta_model, t5_model,
            primary_head, secondary_heads, primary_le, secondary_les,
            similarity_threshold, prob_threshold, remaining_prob_threshold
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

    # Composed emotions metrics
    metrics = {}
    if y_true_composed:
        valid_labels = sorted(set(y_true_composed + [c for c in y_pred_composed if c]))
        cm_composed = confusion_matrix(y_true_composed, y_pred_composed, labels=valid_labels)
        plt.figure(figsize=(10, 8))
        ConfusionMatrixDisplay(cm_composed, display_labels=valid_labels).plot(cmap="Greens", xticks_rotation=45)
        plt.title(f"Composed Emotion Confusion Matrix (Sim={similarity_threshold}, Prob={prob_threshold}, RemProb={remaining_prob_threshold})")
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_composed_emotions_sim{similarity_threshold}_prob{prob_threshold}_remprob{remaining_prob_threshold}.png')
        plt.close()

        acc_composed = accuracy_score(y_true_composed, y_pred_composed)
        prec_composed, rec_composed, f1_composed, _ = precision_recall_fscore_support(y_true_composed, y_pred_composed, average="macro")

        pd.DataFrame(results_composed).to_csv(f"composed_emotion_evaluation_sim{similarity_threshold}_prob{prob_threshold}_remprob{remaining_prob_threshold}.csv", index=False)
        metrics = {
            'Accuracy': acc_composed,
            'Precision': prec_composed,
            'Recall': rec_composed,
            'F1-score': f1_composed,
            'Total Composed': total_composed,
            'Detected Correctly': detected_correctly,
            'Not Detected': not_detected
        }
        pd.DataFrame([metrics]).to_csv(f"evaluation_metrics_composed_sim{similarity_threshold}_prob{prob_threshold}_remprob{remaining_prob_threshold}.csv", index=False)

    # Print evaluation results
    print(f"\n--- COMPOSED EMOTIONS EVALUATION (Similarity Threshold={similarity_threshold}, Probability Threshold={prob_threshold}, Remaining Prob Threshold={remaining_prob_threshold}) ---")
    print(f"Total Composed Emotions in df1: {total_composed}")
    print(f"Correctly Detected Composed Emotions: {detected_correctly}")
    print(f"Composed Emotions Present but Not Detected: {not_detected}")
    if y_true_composed:
        print(f"Accuracy: {acc_composed:.4f} | Precision: {prec_composed:.4f} | Recall: {rec_composed:.4f} | F1-score: {f1_composed:.4f}")
    else:
        print("No composed emotions correctly classified.")

    return {
        "composed": {"y_true": y_true_composed, "y_pred": y_pred_composed},
        "composed_metrics": {
            "total": total_composed,
            "detected_correctly": detected_correctly,
            "not_detected": not_detected
        },
        "metrics": metrics
    }

def main():
    tokenizer, roberta_model, t5_model = load_models()
    primary_head, secondary_heads = load_heads()
    primary_le, secondary_les = load_label_encoders()

    # Load the dataset for composed emotions
    df1 = pd.read_csv("Test_data.csv")

    valid_composed_emotions = [e.lower() for e in composed_emotions.keys()]

    # Filter df1 for valid composed emotions in emotion_label1
    df1 = df1[df1['emotion_label1'].str.lower().isin(valid_composed_emotions)]

    # Debug: Print dataset info
    print(f"Size of df1 (composed): {len(df1)}")
    print(f"emotion_label1 values (composed):\n{df1['emotion_label1'].value_counts()}")

    # Test multiple similarity, probability, and remaining probability thresholds
    similarity_thresholds = [0.60, 0.65, 0.70, 0.75]
    prob_thresholds = [0.01, 0.05, 0.10]
    remaining_prob_thresholds = [0.05, 0.10, 0.15]
    all_results = []

    for sim_threshold in similarity_thresholds:
        for prob_threshold in prob_thresholds:
            for rem_prob_threshold in remaining_prob_thresholds:
                print(f"\nEvaluating with Similarity Threshold={sim_threshold}, Probability Threshold={prob_threshold}, Remaining Prob Threshold={rem_prob_threshold}")
                results = evaluate(
                    df1, tokenizer, roberta_model, t5_model, primary_head,
                    secondary_heads, primary_le, secondary_les,
                    sim_threshold, prob_threshold, rem_prob_threshold
                )
                all_results.append({
                    "similarity_threshold": sim_threshold,
                    "probability_threshold": prob_threshold,
                    "remaining_prob_threshold": rem_prob_threshold,
                    "results": results
                })

    # Save combined metrics
    combined_metrics = []
    for result in all_results:
        sim_threshold = result["similarity_threshold"]
        prob_threshold = result["probability_threshold"]
        rem_prob_threshold = result["remaining_prob_threshold"]
        metrics = result["results"]["metrics"]
        if metrics:
            metrics.update({
                "Similarity_Threshold": sim_threshold,
                "Probability_Threshold": prob_threshold,
                "Remaining_Prob_Threshold": rem_prob_threshold
            })
            combined_metrics.append(metrics)
    
    if combined_metrics:
        pd.DataFrame(combined_metrics).to_csv("combined_evaluation_metrics_composed.csv", index=False)

    return all_results

if __name__ == "__main__":
    main()
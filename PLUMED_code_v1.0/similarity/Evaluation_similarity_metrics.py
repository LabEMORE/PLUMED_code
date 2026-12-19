import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import confusion_matrix
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ====== OUTPUT FOLDER ======
base_output_dir = "valutazione_metriche_similarita"
os.makedirs(base_output_dir, exist_ok=True)

# ====== MODELS ======
model_ckpts = {
    "multilingual-paraphrase-mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "roberta": "sentence-transformers/all-roberta-large-v1",
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "all-MPNet-base-v2": "sentence-transformers/all-MPNet-base-v2",
    "paraphrase-distilroberta-base-v1": "sentence-transformers/paraphrase-distilroberta-base-v1",
    "multi-qa-mpnet-base-dot-v1": "sentence-transformers/multi-qa-mpnet-base-dot-v1",
    "sentence-t5-large": "sentence-transformers/sentence-t5-large"
}

# ====== SIMILARITY FUNCTIONS ======
def jaccard_sim(u, v):
    intersection = np.sum(np.minimum(u, v))
    union = np.sum(np.maximum(u, v))
    return intersection / union if union > 0 else 0

def dice_sim(u, v):
    intersection = np.sum(np.minimum(u, v))
    return 2 * intersection / (np.sum(u) + np.sum(v)) if (np.sum(u) + np.sum(v)) > 0 else 0

def three_way_jaccard(u, v):
    a = np.sum(u * v)
    b = np.sum(u * (1 - v))
    c = np.sum((1 - u) * v)
    return a / (a + b + c) if (a + b + c) > 0 else 0

def sokal_sneath_1(u, v):
    a = np.sum(u * v)
    b = np.sum(u * (1 - v)) + np.sum((1 - u) * v)
    return a / (a + 2*b) if (a + 2*b) > 0 else 0

def sokal_sneath_2(u, v):
    a = np.sum(u * v)
    b = np.sum(u * (1 - v)) + np.sum((1 - u) * v)
    return 2 * a / (2 * a + b) if (2 * a + b) > 0 else 0

def roger_tanimoto(u, v):
    a = np.sum(u * v)
    b = np.sum(u * (1 - v)) + np.sum((1 - u) * v)
    c = np.sum((1 - u) * (1 - v))
    return (a + c) / (a + 2 * b + c) if (a + 2 * b + c) > 0 else 0

def faith(u, v):
    a = np.sum(u * v)
    b = np.sum(u * (1 - v)) + np.sum((1 - u) * v)
    return a + 0.5 * b

similarity_functions = {
    "cosine": lambda u, v: cosine_similarity([u], [v])[0][0],
    "jaccard": jaccard_sim,
    "dice": dice_sim,
    "3w-jaccard": three_way_jaccard,
    "sokal_sneath_1": sokal_sneath_1,
    "sokal_sneath_2": sokal_sneath_2,
    "roger_tanimoto": roger_tanimoto,
    "faith": faith,
}

# ====== kNN CLASSIFICATION WITH A CUSTOM METRIC ======
def classify_with_custom_similarity(embeddings, labels, k_list, sim_fn):
    label_set = sorted(set(labels))
    label_to_idx = {label: i for i, label in enumerate(label_set)}
    idx_to_label = {i: label for label, i in label_to_idx.items()}
    accuracies = {}

    for k in k_list:
        correct = 0
        preds = []
        reals = []

        for i in range(len(embeddings)):
            sims = []
            for j in range(len(embeddings)):
                if i != j:
                    sims.append((j, sim_fn(embeddings[i], embeddings[j])))
            sims = sorted(sims, key=lambda x: x[1], reverse=True)[:k]
            top_k_labels = [labels[j] for j, _ in sims]
            most_common = Counter(top_k_labels).most_common(1)[0][0]
            preds.append(label_to_idx[most_common])
            reals.append(label_to_idx[labels[i]])
            if most_common == labels[i]:
                correct += 1

        accuracy = correct / len(labels)
        accuracies[k] = accuracy
    return accuracies, idx_to_label

# ====== DATASET ======
df = pd.read_csv("final_emotion_dataset.csv")
df = df.dropna(subset=["sentence", "emotion_label2"])
selected_labels = ['anger', 'anticipation', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'trust']
df_filtered = df[df["emotion_label2"].isin(selected_labels)]

# ====== LOOP OVER MODELS ======
for model_name, model_path in model_ckpts.items():
    print(f"\n=== Evaluation with model: {model_name} ===")

    model_output_dir = os.path.join(base_output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    # 500 utterances per label (balanced)
    df_sampled = df_filtered.groupby("emotion_label2").apply(lambda x: x.sample(n=500, random_state=42)).reset_index(drop=True)

    texts = df_sampled["sentence"].tolist()
    labels = df_sampled["emotion_label2"].tolist()

    # Embedding
    print(f"Computing embeddings with {model_name}...")
    model = SentenceTransformer(model_path)
    embeddings = [model.encode(text, convert_to_numpy=True) for text in texts]
    embeddings = np.array(embeddings)

    # Evaluate the similarity measures
    all_results = {}
    k_list = [1, 3, 5, 9]

    for metric_name, sim_fn in similarity_functions.items():
        print(f"  Metric: {metric_name}")
        accs, idx_to_label = classify_with_custom_similarity(embeddings, labels, k_list, sim_fn)
        all_results[metric_name] = accs
        for k, acc in accs.items():
            print(f"    k={k}: acc={acc:.4f}")

    # Plot
    plt.figure(figsize=(12, 6))
    for metric, accs in all_results.items():
        plt.plot(k_list, list(accs.values()), marker='o', label=metric, linewidth=2)
    plt.title(f"Accuracy - {model_name}", fontsize=15)
    plt.xlabel("k nearest neighbours", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(model_output_dir, "accuratezze_per_metriche.png"))
    plt.close()

    # Results CSV
    df_results = pd.DataFrame.from_dict(all_results, orient='index')
    df_results.columns = [f"k={k}" for k in k_list]
    df_results.to_csv(os.path.join(model_output_dir, "accuratezze_per_metriche.csv"))

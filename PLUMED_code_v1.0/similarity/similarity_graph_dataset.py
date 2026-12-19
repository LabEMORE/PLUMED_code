import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
import faiss
import matplotlib.pyplot as plt

# Define emotions for filtering
primary_emotions = [
    "joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation", "neutral"
]

secondary_emotions = [
    "serenity", "ecstasy", "acceptance", "admiration", "apprehension", "terror",
    "distraction", "amazement", "pensiveness", "grief", "boredom", "loathing",
    "annoyance", "rage", "interest", "vigilance", "neutral",
    "joy", "trust", "fear", "surprise", "sadness", "disgust", "anger", "anticipation"
]

composed_emotions = [
    "love", "submission", "awe", "disapproval", "remorse", "contempt",
    "aggressiveness", "optimism"
]

def load_model():
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer("sentence-transformers/sentence-t5-base")
    print("Model loaded.")
    return model

def compute_similarity(text, label, model):
    # Encode text and label
    text_emb = model.encode(text).astype('float32').reshape(1, -1)
    label_emb = model.encode(label).astype('float32').reshape(1, -1)
    
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(text_emb)
    faiss.normalize_L2(label_emb)
    
    # Compute cosine similarity using FAISS
    index = faiss.IndexFlatIP(text_emb.shape[1])
    index.add(label_emb)
    D, _ = index.search(text_emb, 1)
    return D[0][0]

def plot_bar_chart(labels, values, title, filename, figsize, colormap):
    plt.figure(figsize=figsize)
    colors = colormap(np.linspace(0, 1, len(labels)))
    bars = plt.bar(labels, values, color=colors)
    plt.title(title, fontsize=14)
    plt.xlabel('Emotion Labels', fontsize=12)
    plt.ylabel('Mean Similarity', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.ylim(0, 1)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.3f}',
                 ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def main():
    # Load datasets
    print("Loading datasets...")
    try:
        df1 = pd.read_csv("final_emotion_dataset.csv")
        df2 = pd.read_csv("Test_data.csv")
    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure 'final_emotion_dataset.csv' and 'test_comprehension.csv' are in the working directory.")
        return
    
    # Combine datasets
    df = pd.concat([df1, df2], ignore_index=True)
    print(f"Combined dataset size: {len(df)}")
    
    # Convert labels to lowercase for consistency
    df['emotion_label1'] = df['emotion_label1'].str.lower()
    df['emotion_label2'] = df['emotion_label2'].str.lower()
    
    # Load SentenceTransformer model
    model = load_model()
    
    # Initialize dictionaries to store similarities
    similarities_primary = {emo: [] for emo in primary_emotions}
    similarities_secondary = {emo: [] for emo in secondary_emotions}
    similarities_composed = {emo: [] for emo in composed_emotions}
    
    # Compute similarities for each row
    for _, row in df.iterrows():
        sentence = row['sentence']
        label1 = row['emotion_label1']
        label2 = row['emotion_label2']
        
        # Compute similarity for emotion_label1 (secondary and composed emotions)
        if label1 in secondary_emotions:
            sim1 = compute_similarity(sentence, label1, model)
            similarities_secondary[label1].append(sim1)
        if label1 in composed_emotions:
            sim1 = compute_similarity(sentence, label1, model)
            similarities_composed[label1].append(sim1)
        
        # Compute similarity for emotion_label2 (primary emotions)
        if label2 in primary_emotions:
            sim2 = compute_similarity(sentence, label2, model)
            similarities_primary[label2].append(sim2)
    
    # Compute mean similarities
    mean_sim_primary = {emo: np.mean(sims) if sims else 0 for emo, sims in similarities_primary.items()}
    mean_sim_secondary = {emo: np.mean(sims) if sims else 0 for emo, sims in similarities_secondary.items()}
    mean_sim_composed = {emo: np.mean(sims) if sims else 0 for emo, sims in similarities_composed.items()}
    
    # Plot bar chart for primary emotions (emotion_label2)
    plot_bar_chart(
        labels=list(mean_sim_primary.keys()),
        values=list(mean_sim_primary.values()),
        title='Mean Cosine Similarity for Primary Emotions (Emotion Label 2)',
        filename='mean_similarity_primary_emotions.png',
        figsize=(10, 6),
        colormap=plt.cm.Set1
    )
    
    # Plot bar chart for secondary emotions (emotion_label1)
    plot_bar_chart(
        labels=list(mean_sim_secondary.keys()),
        values=list(mean_sim_secondary.values()),
        title='Mean Cosine Similarity for Secondary Emotions (Emotion Label 1)',
        filename='mean_similarity_secondary_emotions.png',
        figsize=(15, 6),
        colormap=plt.cm.tab20
    )
    
    # Plot bar chart for composed emotions (emotion_label1)
    plot_bar_chart(
        labels=list(mean_sim_composed.keys()),
        values=list(mean_sim_composed.values()),
        title='Mean Cosine Similarity for Composed Emotions (Emotion Label 1)',
        filename='mean_similarity_composed_emotions.png',
        figsize=(10, 6),
        colormap=plt.cm.Set2
    )
    
    print("Graphs saved as 'mean_similarity_primary_emotions.png', 'mean_similarity_secondary_emotions.png', and 'mean_similarity_composed_emotions.png'")

if __name__ == "__main__":
    main()
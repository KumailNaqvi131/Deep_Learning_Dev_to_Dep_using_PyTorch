"""
Chapter 4 — Real-world data representation using tensors
Topic 6: Text embeddings (book sections 4.5.4-4.5.5)

One-hot vectors are huge (one column per word) and say nothing about meaning: every
pair of words is equally far apart. An *embedding* maps each word to a short vector
of floats, ideally so that similar words get nearby vectors.

1. A hand-made 2D embedding, like the book's figure 4.7 (fruit / flower / dog axes)
2. nn.Embedding: a learnable lookup table, the same as one-hot @ weight matrix
3. Embeddings as a blueprint for any categorical data with many categories

Run:
    python 06_text_embeddings.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. A hand-made embedding: x axis = "fruit-ness" vs "flower-ness", y axis = colour ----------------
hand_made = {
    "apple": (0.9, 0.9), "banana": (0.8, 0.3), "cherry": (0.9, 1.0),
    "rose": (-0.9, 0.95), "tulip": (-0.8, 0.6), "daisy": (-0.85, 0.1),
    "red": (0.0, 1.0), "yellow": (0.0, 0.3),
}
words = list(hand_made)
vectors = torch.tensor([hand_made[w] for w in words])
print("hand-made 2D embeddings: similar words are close")
dist = torch.cdist(vectors, vectors)            # Euclidean distance between every pair
for i, w in enumerate(words):
    nearest = [words[j] for j in dist[i].argsort()[1:3]]   # [0] is the word itself
    print(f"  {w:7s} -> nearest: {nearest}")

# With one-hot vectors every pair has similarity 0:
one_hot = torch.eye(len(words))
print("one-hot similarity apple/cherry:", F.cosine_similarity(one_hot[0], one_hot[2], dim=0).item())

# 2. nn.Embedding ----------------------------------------------------------------------------------
vocab = {w: i for i, w in enumerate(words)}
embedding = nn.Embedding(num_embeddings=len(vocab), embedding_dim=4)
sentence = ["red", "apple", "yellow", "banana"]
idx = torch.tensor([vocab[w] for w in sentence])
print("\nword indices      :", idx.tolist())
print("embedded sentence :", tuple(embedding(idx).shape), "(words x embedding size)")

# An embedding lookup is exactly a one-hot vector times the weight matrix (but much faster)
one_hot_sentence = F.one_hot(idx, len(vocab)).float()
same = torch.allclose(one_hot_sentence @ embedding.weight, embedding(idx))
print("one_hot @ weight == embedding(idx):", same)
print("the weights are learnable parameters:", embedding.weight.requires_grad)

# 3. The blueprint: any categorical column with many values ----------------------------------------
# e.g. 10,000 product ids: one-hot = 10,000 columns, an embedding = 16 learned floats each
products = nn.Embedding(10_000, 16)
batch_of_ids = torch.randint(0, 10_000, (32,))
print("\n32 product ids ->", tuple(products(batch_of_ids).shape), "instead of (32, 10000) one-hot")

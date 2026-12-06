
import numpy as np
from sentence_transformers import SentenceTransformer

# STEP 1: Load previously saved data (step 6 saved embedding adn chunk or else they are lost once program exit)
embeddings = np.load("embeddings.npy")
chunks = np.load("chunks.npy", allow_pickle=True)

print("Loaded embeddings:", embeddings.shape)
print("Loaded chunks:", len(chunks))

# STEP 2: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# STEP 3: Ask a question
question = "What are the government initiatives?"

# STEP 4: Convert ONLY the question into an embedding
question_embedding = model.encode(
    [question],
    normalize_embeddings=True
)[0]

print("\nQuestion embedding shape:", question_embedding.shape)

# STEP 5: Compare question against saved embeddings
scores = embeddings @ question_embedding

# STEP 6: Retrieve top 3 chunks
top_3 = np.argsort(scores)[::-1][:3]

# STEP 7: Display results
for rank, index in enumerate(top_3, 1):
    print("\nRank:", rank)
    print("Chunk:", index)
    print("Similarity:", round(float(scores[index]), 4))
    print("Text:", chunks[index])

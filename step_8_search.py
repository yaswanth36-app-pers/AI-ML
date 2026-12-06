
import numpy as np
from sentence_transformers import SentenceTransformer

# Load saved data
embeddings = np.load("embeddings.npy")
chunks = np.load("chunks.npy", allow_pickle=True)

# Load model (needed to convert questions into embeddings)
model = SentenceTransformer("all-MiniLM-L6-v2")


def search_documents(question, top_k=5):
    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    scores = embeddings @ question_embedding
    top_indices = np.argsort(scores)[::-1][:top_k]

    print("\nQuestion:", question)

    for rank, index in enumerate(top_indices,1):
        print(f"\nRank: {rank}")
        print("Similarity:", round(float(scores[index]), 4))
        print("Text:", chunks[index])


# Try different questions
search_documents("What are the government initiatives?")
search_documents("What is the market size of the Indian economy?")
search_documents("What does the document say about employment?")

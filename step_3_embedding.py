import numpy as np
from sentence_transformers import SentenceTransformer
from utils import get_chunks

chunks = get_chunks("sample.pdf")
print("Total chunks:", len(chunks))

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks, normalize_embeddings=True)

print("Shape:", embeddings.shape)
print("First vector, first 10 numbers:", embeddings[0][:10])
print("Vector length (norm):", np.linalg.norm(embeddings[0]))
print(embeddings[0].shape)
print("Total numbers:", embeddings.size)

##print("\nFirst chunk:")
##print(embeddings[0])

##print("\nSecond chunk:")
print(embeddings[1])

###print("\nAre they identical?")
print(np.array_equal(embeddings[0], embeddings[1]))
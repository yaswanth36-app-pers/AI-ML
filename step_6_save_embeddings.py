import numpy as np
from sentence_transformers import SentenceTransformer
from utils import get_chunks

# Load PDF chunks
chunks = get_chunks("sample.pdf")

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(
    chunks,
    normalize_embeddings=True
)

# Save embeddings
np.save("embeddings.npy", embeddings)

# Save chunks
np.save("chunks.npy", np.array(chunks))

print("Embeddings saved!")
print("Chunks saved!")
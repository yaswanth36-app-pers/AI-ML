
import chromadb

# 1. Create a persistent local database
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# 2. Create a collection
collection = client.get_or_create_collection(
    name="rag_learning"
)

# 3. Add documents
collection.add(
    ids=["doc1", "doc2", "doc3"],
    documents=[
        "Python is a programming language",
        "Machine learning learns patterns from data",
        "Vector databases store numerical embeddings"
    ]
)

# 4. Search for similar documents
results = collection.query(
    query_texts=["What is machine learning?"],
    n_results=2
)

# 5. Print results
print(results["ids"])
print(results["documents"])
print(results["distances"])

from sentence_transformers import SentenceTransformer
import numpy as np

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Sample notes (your data)
documents = [
    "Newton's first law states that an object remains at rest unless acted upon.",
    "Force equals mass times acceleration.",
    "Every action has an equal and opposite reaction."
]

# Store embeddings
vector_store = []

for doc in documents:
    embedding = model.encode(doc)
    vector_store.append((doc, embedding))

# Search function
def search(query):
    query_embedding = model.encode(query)
    
    scores = []
    for doc, emb in vector_store:
        score = np.dot(query_embedding, emb)
        scores.append((score, doc))
    
    scores.sort(reverse=True)
    return scores[:2]

# Ask question
query = "Explain Newton laws"
results = search(query)

print("\nRelevant results:\n")
for score, doc in results:
    print("-", doc)
    context = " ".join([doc for _, doc in results])

print("\nAI Answer:\n")
print("Based on your notes:", context)
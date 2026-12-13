
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer

# Step 1: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Read the original chunks
with open("chunks_output.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Extract individual chunks
chunks = []
current_chunk = ""

for line in text.splitlines():
    if line.startswith("----- CHUNK"):
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        current_chunk = ""
    else:
        current_chunk += line + " "

if current_chunk.strip():
    chunks.append(current_chunk.strip())

print("Total chunks:", len(chunks))

# Step 3: Generate embeddings
embeddings = model.encode(chunks)

# Convert embeddings into float32
embeddings = np.array(embeddings, dtype="float32")

# Step 4: Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Step 5: Add vectors to FAISS
index.add(embeddings)

print("\nVectors stored successfully!")
print("Total vectors in FAISS:", index.ntotal)

# Step 6: Ask a question
query = "What is the company headquarters?"

# Step 7: Convert question into an embedding
query_embedding = model.encode([query])

query_embedding = np.array(
    query_embedding,
    dtype="float32"
)

# Step 8: Search FAISS
k = 3

distances, indices = index.search(query_embedding, k)

# Step 9: Display retrieved chunks
print("\nUser Question:", query)
print("\nRelevant chunks:")

for rank, chunk_index in enumerate(indices[0], start=1):

    if chunk_index == -1:
        continue

    print(f"\nResult {rank}")
    print(chunks[chunk_index])
    print("Distance:", distances[0][rank - 1])

# Step 10: Save FAISS index
faiss.write_index(index, "faiss_index.bin")

print("\nFAISS index saved successfully!")

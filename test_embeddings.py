
from sentence_transformers import SentenceTransformer

# Step 1: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Read our chunks
with open("chunks_output.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Step 3: Extract individual chunks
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

# Step 4: Convert chunks into embeddings
embeddings = model.encode(chunks)

# Step 5: Display the results
print("\nEmbedding shape:", embeddings.shape)

for index, embedding in enumerate(embeddings, start=1):
    print(f"\nChunk {index}")
    print("Vector dimensions:", len(embedding))
    print("First 10 values:", embedding[:10])

# Step 6: Save embeddings
import numpy as np

np.save("embeddings.npy", embeddings)

print("\nEmbeddings generated successfully!")

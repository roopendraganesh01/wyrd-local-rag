import chromadb
from chromadb.utils import embedding_functions
import ollama

# Load wiki content
with open("wiki.txt", "r", encoding="utf-8") as f:
    wiki_text = f.read()

# Chunking (~800 characters)
chunks = []
current_chunk = ""

for line in wiki_text.split("\n"):
    if len(current_chunk) + len(line) < 800:
        current_chunk = current_chunk + " " + line
    else:
        chunks.append(current_chunk.strip())
        current_chunk = line

if current_chunk:
    chunks.append(current_chunk.strip())

print("Total chunks created:", len(chunks))

# Embedding model
embedding_function = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434"
)

# Vector database
client = chromadb.Client()

collection = client.get_or_create_collection(
    name="wyrd_wiki",
    embedding_function=embedding_function
)

# Prevent duplicate indexing
existing = collection.count()

if existing == 0:
    for i, chunk in enumerate(chunks):
        if chunk.strip() != "":
            collection.add(
                documents=[chunk],
                ids=[str(i)]
            )
    print("Wiki stored successfully!")
else:
    print("Wiki already indexed. Skipping embedding.")

# Question loop
while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    # Log questions
    with open("query_log.txt", "a", encoding="utf-8") as log:
        log.write(question + "\n")

    # Retrieve context
    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    retrieved_docs = results["documents"][0]

    context = ""
    for i, doc in enumerate(retrieved_docs):
        context += "\n--- Chunk " + str(i+1) + " ---\n" + doc + "\n"

    prompt = f"""
You must answer strictly using the provided context.
If the answer is not clearly present, say: I don't know based on the wiki.

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nAnswer:\n")
    print(response["message"]["content"])

    print("\nSources used:\n")
    for i, doc in enumerate(retrieved_docs):
        print("Chunk", i+1, ":", doc[:200], "...")
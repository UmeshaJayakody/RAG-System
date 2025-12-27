import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize ChromaDB Client with persistence
chroma_client = chromadb.PersistentClient(path="chroma_persistence_storage")
collection_name = "document_qa_collection"
collection = chroma_client.get_or_create_collection(
    name=collection_name
)

# Function to load documents from a directory
def load_documents_from_directory(directory_path):
    documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            with open(os.path.join(directory_path, filename), 'r', encoding='utf-8') as file:
                content = file.read()
                documents.append({"id": filename, "text": content})
    return documents

# Function to split documents into chunks
def split_text(text, chunk_size=500, chunk_overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks

# Load document from the specified directory
directory_path = "./store"
documents = load_documents_from_directory(directory_path)

print(f"(1)====> Loaded {len(documents)} documents from {directory_path}")

# split documents into chunks
chunked_documents = []
for doc in documents:
    chunks = split_text(doc["text"])
    print(f"    [+] Splitting document ID: {doc['id']} into {len(chunks)} chunks.")
    for i, chunk in enumerate(chunks):
        chunked_documents.append({
            "id": f"{doc['id']}_chunk_{i}",
            "text": chunk
        })
print(f"(2)====> Total chunks created: {len(chunked_documents)}")

# Local embedding function
def get_local_embeddings(texts, model_name="all-mpnet-base-v2"):
    if SentenceTransformer is None:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: pip install sentence-transformers"
        )
    if not hasattr(get_local_embeddings, "model"):
        get_local_embeddings.model = SentenceTransformer(model_name)
    model = get_local_embeddings.model
    embeddings = model.encode(texts, show_progress_bar=False, batch_size=32, convert_to_numpy=True)
    try:
        return embeddings.tolist()
    except Exception:
        return list(embeddings)


def get_embeddings(texts):
    return get_local_embeddings(texts)

# Generate embeddings for the document chunks in batches
BATCH_SIZE = 16

for i in range(0, len(chunked_documents), BATCH_SIZE):
    batch = chunked_documents[i : i + BATCH_SIZE]
    texts = [d["text"] for d in batch]
    print(f"    [+] Generating embeddings for chunks {i}..{i+len(batch)-1}")
    embeddings = get_embeddings(texts)
    for d, emb in zip(batch, embeddings):
        d["embedding"] = emb
print(f"(3)====> Generated embeddings for {len(chunked_documents)} chunks.")


# Upsert chunks with embeddings into ChromaDB
for doc in chunked_documents:
    print(f"    [+] Upserting chunk ID: {doc['id']}")
    collection.upsert(
        ids=[doc["id"]],
        documents=[doc["text"]],
        embeddings=[doc["embedding"]],
    )
print(f"(4)====> Upserted {len(chunked_documents)} chunks into ChromaDB collection '{collection_name}'.")

# Function to query documents with embeddings
def query_documents(question, n_results=2):
    # Generate embedding for the question
    question_embedding = get_embeddings([question])[0]
    result = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
    )

    # Extract the relevant chunks
    relevant_chunks = [doc for sublist in result['documents'] for doc in sublist]
    print(f"(5)====> Retrieved {len(relevant_chunks)} relevant chunks for the query.")
    return relevant_chunks

# function to generate answer from chunks using OpenAI
def generate_answer_from_chunks(question, relevant_chunks):
    combined_text = "\n".join(relevant_chunks)
    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Answer the question based on the provided information. Keep the answer concise and relevant."},
            {"role": "user", "content": f"Question: {question}\n\nInformation:\n{combined_text}"}
        ]
    )
    answer = response.choices[0].message.content
    return answer

print("\n")
print("======================with openai==========================")
# Example query with OpenAI answer generation
question = "Who is Umesha Jayakody?"
relevant_chunks = query_documents(question, n_results=2)
answer = generate_answer_from_chunks(question, relevant_chunks)
print(f"(6)====> Generated Answer:\n{answer}")

print("\n")
print("=======================without openai=========================")
# Example query without OpenAI (just retrieved information)
question2 = "Who is Umesha Jayakody?"
relevant_chunks2 = query_documents(question2, n_results=5)
answer2 = "\n".join(relevant_chunks2)
print(f"(7)====> Retrieved Information:\n{answer2}")

print("\n")
print("=====> Process completed successfully.")
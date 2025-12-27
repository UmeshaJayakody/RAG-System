from utils.helper_utils import load_chroma, project_embeddings, word_wrap
from pypdf import PdfReader
import os
from openai import OpenAI
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter
import umap
import matplotlib.pyplot as plt

# Load environment variables from .env file
load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

# Configuration
SAVE_PLOT = True  # Set to False if you don't want to save the plot

# Get the PDF text
reader = PdfReader("./store/Umesha_Jayakody_CSE .pdf")
pdf_text = [page.extract_text() for page in reader.pages]
pdf_text = "\n".join(pdf_text)

print("[1]===== PDF Text Extraction")
print(f"Total Characters in PDF: {len(pdf_text)}")

# Split the text into smaller chunks
character_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=1000,
    chunk_overlap=200,
)
character_split_texts = character_splitter.split_text(pdf_text)

print("[2]===== Text Splitting")
print(f"Total Chunks: {len(character_split_texts)}")

token_splitter = SentenceTransformersTokenTextSplitter(
    model_name="all-MiniLM-L6-v2",
    chunk_size=500,
    chunk_overlap=50,
)
token_split_texts = []
for chunk in character_split_texts:
    token_split_texts.extend(token_splitter.split_text(chunk))

print("[3]===== Token Based Text Splitting")
print(f"Total Chunks after Token Based Splitting: {len(token_split_texts)}")

# Load ChromaDB
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

print("[4]===== Embedding the text chunks")

chroma_client = chromadb.Client()
chroma_collection = chroma_client.create_collection(
    name="pdf_chunks_collection",
    embedding_function=embedding_function
)

# Extract the embeddings of the token split texts
ids = [str(i) for i in range(len(token_split_texts))]
chroma_collection.add(
    documents=token_split_texts,
    ids=ids
)

print("[5]===== ChromaDB Vector Store Created")
print(f"Total Vectors in ChromaDB: {chroma_collection.count()}")

query = "What is Umesha's educational background?"

result = chroma_collection.query(
    query_texts=[query],
    n_results=2
)

print("[6]===== Retrieved Relevant Chunks from ChromaDB")
retrieved_chunks = result['documents'][0]
for i, chunk in enumerate(retrieved_chunks):
    print(f"--- Chunk {i+1} ---")
    print(word_wrap(chunk, width=80))
    print()

# Generate answer using OpenAI
def generate_answer(query, retrieved_chunks, openai_api_key):
    client = OpenAI(api_key=openai_api_key)
    context = "\n\n".join(retrieved_chunks)
    prompt = f"Use the following context to answer the question:\n\nContext: {context}\n\nQuestion: {query}\n\nAnswer:"
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=200,
        temperature=0.2,
    )
    return response.choices[0].message.content

answer = generate_answer(query, retrieved_chunks, openai_api_key)

print("[7]===== Generated Answer")
print("Answer:")
print(answer)

print("======================== Joint Query =========================")

original_query = "What is Umesha's educational background?"
hypothetical_answer = generate_answer(original_query, retrieved_chunks, openai_api_key)

print("[9]===== Generated Hypothetical Answer for Query Expansion")
print("Hypothetical Answer:")
print(hypothetical_answer)

joint_query = f"{original_query}{hypothetical_answer}"

print("[10]===== Created Joint Query")
print(word_wrap(joint_query))

result = chroma_collection.query(
    query_texts=joint_query,
    n_results=5,
    include=["documents", "embeddings"]
)

print("[11]===== Retrieved Documents for Joint Query")

retrieved_documents = result['documents'][0]
for i, chunk in enumerate(retrieved_documents):
    print(f"--- Retrieved Chunk {i+1} ---")
    print(word_wrap(chunk, width=80))
    print()

embeddings = chroma_collection.get(include=["embeddings"])['embeddings']
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)

retrieved_embeddings = result['embeddings'][0]
original_query_embedding = embedding_function([original_query])
augmented_query_embedding = embedding_function([joint_query])

projected_original_query_embedding = project_embeddings(original_query_embedding, umap_transform)
projected_augmented_query_embedding = project_embeddings(augmented_query_embedding, umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

print("[12]===== Projected Embeddings for Visualization")

# Plot the projected query and retrieved embeddings in embedding space
plt.figure(figsize=(10, 8))
plt.scatter(
    projected_dataset_embeddings[:, 0],
    projected_dataset_embeddings[:, 1],
    s=10,
    color='gray',
)
plt.scatter(
    projected_retrieved_embeddings[:, 0],
    projected_retrieved_embeddings[:, 1],
    s=100,
    facecolors='none',
    edgecolors='green',
)
plt.scatter(
    projected_original_query_embedding[:, 0],
    projected_original_query_embedding[:, 1],
    s=150,
    color='red',
    marker='X'
)
plt.scatter(
    projected_augmented_query_embedding[:, 0],
    projected_augmented_query_embedding[:, 1],
    s=150,
    color='Orange',
    marker='X'
)

plt.gca().set_aspect('equal', 'datalim')
plt.title(f"{original_query}")
plt.axis('off')

if SAVE_PLOT:
    plt.savefig('embedding_plot.png')
    print("[13]===== Plot Saved")
    print("Plot saved as embedding_plot.png")
else:
    print("[13]===== Plot Not Saved")
    print("Plot not saved (SAVE_PLOT is False)")
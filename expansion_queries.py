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

# Generate related questions using OpenAI
def generate_questions(query, retrieved_chunks, openai_api_key):
    client = OpenAI(api_key=openai_api_key)
    context = "\n\n".join(retrieved_chunks)
    prompt = f"""You are a knowledgeable assistant.
For the given question, propose up to five related questions to assist them in finding the information they need.
Provide concise, single-topic questions (without compounding sentences) that cover various aspects of the topic.
Ensure each question is complete and directly related to the original inquiry.
List each question on a separate line without numbering.

Context: {context}
Question: {query}"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a knowledgeable assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=200,
        temperature=0.2,
    )
    content = response.choices[0].message.content
    content = content.split("\n")
    return content

original_query = (
    "What is Umesha's educational background?"
)
aug_queries = generate_questions(original_query, retrieved_chunks, openai_api_key)

print("[7]===== Generated Augmented Queries")
# 1. First step show the augmented queries
for query in aug_queries:
    print("\n", query)

print("[8]===== Created Joint Query")
# 2. concatenate the original query with the augmented queries
joint_query = [
    original_query
] + aug_queries  # original query is in a list because chroma can actually handle multiple queries, so we add it in a list

print("======> \n\n", joint_query)

print("[9]===== Retrieved Documents for Joint Query")
results = chroma_collection.query(
    query_texts=joint_query, n_results=5, include=["documents", "embeddings", "distances"]
)
retrieved_documents = results["documents"]
retrieved_distances = results["distances"]

# Print all retrieved documents for each query
print("All Retrieved Documents:")
for i, (query, docs) in enumerate(zip(joint_query, retrieved_documents)):
    print(f"\nQuery {i+1}: {query}")
    for j, doc in enumerate(docs):
        print(f"  Doc {j+1}:")
        print(word_wrap(doc, width=80))
        print()

# Collect all chunks with their distances
all_chunks_with_distances = []
for query_docs, query_distances in zip(retrieved_documents, retrieved_distances):
    for doc, dist in zip(query_docs, query_distances):
        all_chunks_with_distances.append((doc, dist))

# Find unique chunks with their best (lowest) distance
unique_chunks_dict = {}
for doc, dist in all_chunks_with_distances:
    if doc not in unique_chunks_dict or dist < unique_chunks_dict[doc]:
        unique_chunks_dict[doc] = dist

# Rank chunks by distance (ascending)
ranked_chunks = sorted(unique_chunks_dict.items(), key=lambda x: x[1])

print("[10]===== Ranked Chunks")
for rank, (chunk, distance) in enumerate(ranked_chunks, 1):
    print(f"Rank {rank} - Distance: {distance:.4f}")
    print(word_wrap(chunk, width=80))
    print()

# Find the best chunk (lowest distance)
best_chunk, best_distance = ranked_chunks[0]

print("[11]===== Best Chunk Found")
print(f"Best Distance: {best_distance}")
print("Best Chunk:")
print(word_wrap(best_chunk, width=80))
print()

# Deduplicate the retrieved documents
unique_documents = set()
for documents in retrieved_documents:
    for document in documents:
        unique_documents.add(document)

# Generate answer using OpenAI with top ranked chunks
def generate_answer(query, ranked_chunks, top_k=3, openai_api_key=None):
    # Take top_k chunks
    top_chunks = [chunk for chunk, _ in ranked_chunks[:top_k]]
    context = "\n\n".join(top_chunks)
    client = OpenAI(api_key=openai_api_key)
    prompt = f"Use the following context to answer the question:\n\nContext: {context}\n\nQuestion: {query}\n\nAnswer:"
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=300,
        temperature=0.2,
    )
    return response.choices[0].message.content

final_answer = generate_answer(original_query, ranked_chunks, top_k=3, openai_api_key=openai_api_key)

print("[13]===== Final Answer Generated")
print("Final Answer:")
print(final_answer)

print("[14]===== Projected Embeddings for Visualization")
embeddings = chroma_collection.get(include=["embeddings"])["embeddings"]
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)

# 4. We can also visualize the results in the embedding space
original_query_embedding = embedding_function([original_query])
augmented_query_embeddings = embedding_function(joint_query)

project_original_query = project_embeddings(original_query_embedding, umap_transform)
project_augmented_queries = project_embeddings(
    augmented_query_embeddings, umap_transform
)

retrieved_embeddings = results["embeddings"]
result_embeddings = [item for sublist in retrieved_embeddings for item in sublist]

projected_result_embeddings = project_embeddings(result_embeddings, umap_transform)

import matplotlib.pyplot as plt

print("[15]===== Plotting Embeddings")
# Plot the projected query and retrieved documents in the embedding space
plt.figure()
plt.scatter(
    projected_dataset_embeddings[:, 0],
    projected_dataset_embeddings[:, 1],
    s=10,
    color="gray",
)
plt.scatter(
    project_augmented_queries[:, 0],
    project_augmented_queries[:, 1],
    s=150,
    marker="X",
    color="orange",
)
plt.scatter(
    projected_result_embeddings[:, 0],
    projected_result_embeddings[:, 1],
    s=100,
    facecolors="none",
    edgecolors="g",
)
plt.scatter(
    project_original_query[:, 0],
    project_original_query[:, 1],
    s=150,
    marker="X",
    color="r",
)

plt.gca().set_aspect("equal", "datalim")
plt.title(f"{original_query}")
plt.axis("off")
if SAVE_PLOT:
    plt.savefig('embedding_plot.png')
    print("[16]===== Plot Saved")
    print("Plot saved as embedding_plot.png")
else:
    plt.show()  # display the plot
    print("[16]===== Plot Displayed")

# Retrieval-Augmented Generation (RAG) System

This project is a hands-on guide to Retrieval-Augmented Generation (RAG), a method that combines search and AI to answer questions using your own documents. It uses ChromaDB for storing document vectors, OpenAI's GPT models for generating answers, and Sentence Transformers for turning text into numbers (embeddings). You'll learn both the basics and advanced techniques, with clear examples and explanations.


## Key Features

- **Document Loading**: Bring in your own text or PDF files.
- **Text Splitting**: Break big documents into smaller, overlapping pieces for better search.
- **Vector Storage**: Save these pieces as vectors (lists of numbers) in ChromaDB.
- **Smart Search**: Find the most relevant pieces using similarity, not just keywords.
- **Answer Generation**: Use AI to write answers based on the found pieces.
- **Query Expansion**: Make your search smarter by asking related questions.
- **PDF Support**: Extract and use text from PDF files.
- **Visualization**: See how your document pieces are grouped in vector space.


## Project Structure

```
├── Simple-Rag.py              # Basic RAG with text files
├── expansion_queries.py        # Smarter search with query expansion
├── expansion_answer.py         # Advanced answer generation
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── chroma_persistence_storage/ # Where ChromaDB stores vectors
├── store/                      # Your documents (txt/pdf)
├── utils/                      # Helper code
└── images/                     # Diagrams and illustrations
```


## Getting Started

1. **Download the project** to your computer.
2. **Set up a virtual environment** (recommended):
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On Mac/Linux:
   source .venv/bin/activate
   ```
3. **Install the required Python packages**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Add your OpenAI API key**:
   - Create a file called `.env` in the project folder.
   - Add this line (replace with your real key):
     ```
     OPENAI_API_KEY=your_openai_api_key_here
     ```



## How RAG Works (Simple Explanation)

### What are Vector Embeddings?

Vector embeddings turn words or sentences into lists of numbers. These numbers capture the meaning of the text. For example, the words "car" and "automobile" will have similar numbers, so the computer knows they are related.

**Example:**

| Word         | Embedding (short example) |
|--------------|--------------------------|
| car          | [0.12, 0.98, -0.33]      |
| automobile   | [0.13, 0.97, -0.31]      |
| banana       | [-0.55, 0.22, 0.88]      |

The closer the numbers, the more similar the words.

![Vector Embeddings](images/Vector-db-images/Vector%20Embeddings.png)

### The Basic RAG Pipeline

RAG works in three main steps:

1. **Indexing**: Break your documents into small pieces (chunks), turn each chunk into numbers (embeddings), and store them in a database.
2. **Retrieval**: When you ask a question, it is also turned into numbers. The system finds the most similar chunks in the database.
3. **Generation**: The AI uses the found chunks to write a helpful answer.

![Basic RAG Pipeline](images/Rag-images/basic-rag-pipeline.png)

**Example:**

Suppose you have a document about car maintenance. If you ask, "How often should I change my oil?" the system finds the chunk about oil changes and uses it to answer your question.

To run the basic RAG system:
```bash
python Simple-Rag.py
```


## Going Deeper: RAG Challenges and Smarter Techniques

### What Can Go Wrong? (Naive RAG Limitations)

Basic RAG is powerful, but it has some common problems:

- **Misses the Point**: Sometimes, it finds chunks that match words but not the real meaning. For example, searching "apple" might bring up fruit when you wanted the company.
- **Old or Bad Info**: It might use outdated or low-quality chunks.
- **Disconnected Steps**: If the search and answer parts don't work well together, you get generic or off-topic answers.
- **Slow with Big Data**: With lots of documents, it can get slow or miss important info.
- **Not Flexible**: It doesn't adapt well to new topics or user needs without manual changes.

**In short:**
- Sometimes it picks the wrong info (retrieval problem).
- Sometimes the AI makes things up or gives biased answers (generation problem).

### Smarter RAG: Advanced Techniques

To fix these issues, you can use smarter methods like **Query Expansion**:

1. **Query Expansion**: The AI first tries to guess what a good answer might look like. Then, it uses this guess to search for even better chunks in your documents.

**Example:**

If you ask, "What are the benefits of electric cars?" the AI might first generate related questions like "Are electric cars cheaper to run?" or "Do electric cars need less maintenance?" It then searches for answers to these, giving you a more complete and accurate response.


## Example Scripts

### 1. Basic RAG (Simple-Rag.py)

This script loads your text files, splits them, creates embeddings, stores them, and answers questions.

Run it with:
```bash
python Simple-Rag.py
```

### 2. Answer Generation (expansion_answer.py)

This script focuses on generating answers from your documents, even PDFs.

![Query Expansion with Generated Answers](images/Advanced-Rag/Query%20Expansion%20(with%20generated%20answers).png)

Run it with:
```bash
python expansion_answer.py
```

### 3. Query Expansion (expansion_queries.py)

This script shows how to make your search smarter by expanding your question into related ones.

![Query Expansion with Multiple Queries](images/Advanced-Rag/Query%20Expansion%20(with%20multiple%20queries).png)

Run it with:
```bash
python expansion_queries.py
```


## Configuration & Customization

### Environment Variables
- `OPENAI_API_KEY`: Your OpenAI API key (needed for answer generation)

### Script Settings
- **Chunk Size**: How big each text piece is (default: 500 characters)
- **Chunk Overlap**: How much pieces overlap (default: 50 characters)
- **Embedding Model**: Which model to use for embeddings (e.g., `all-mpnet-base-v2`)
- **Number of Results**: How many chunks to retrieve (default: 2-5)


## Dependencies

You'll need these Python packages:

- `sentence-transformers`: Makes text embeddings
- `chromadb`: Stores and searches vectors
- `openai`: Talks to OpenAI's GPT models
- `python-dotenv`: Loads your API key
- `langchain`, `langchain-text-splitters`: Splits text smartly
- `pypdf`: Reads PDF files
- `umap-learn`, `matplotlib`: For visualizing embeddings
- `numpy`, `pandas`: For data handling


## How It All Fits Together

1. **Load Documents**: Put your `.txt` or `.pdf` files in the `store/` folder.
2. **Split and Embed**: The scripts break your files into chunks and turn them into embeddings.
3. **Store in Vector DB**: ChromaDB saves these embeddings for fast searching.
4. **Ask Questions**: Your question is also embedded and used to find the best chunks.
5. **Get Answers**: The AI uses the found chunks to write a helpful answer.
6. **Go Further**: Use query expansion for even smarter results.


## Sample Data

You'll find example documents in the `store/` folder:
- Car guides and articles
- Personal info samples
- A sample PDF resume

To try your own data, just add `.txt` or `.pdf` files to the `store/` folder.


## Troubleshooting & Tips

**Common Problems:**

1. **API Key Issues**: Make sure your `.env` file has the right `OPENAI_API_KEY`.
2. **Database Problems**: If ChromaDB acts up, try deleting the `chroma_persistence_storage/` folder to reset.
3. **Memory Errors**: Lower the batch size or use fewer documents if you run out of memory.
4. **PDF Issues**: Only text-based PDFs work (not scanned images).

**Speed & Quality Tips:**
- Use smaller models for faster results.
- Adjust chunk size and overlap for your document type.
- More overlap = better context, but slower.
- Use a GPU for faster embedding if you have one.


## Contributing

Want to help? Fork this repo, make a new branch, and send a pull request!


## License

This project is open-source. Check the licenses of any libraries you use.


## Acknowledgments

- OpenAI for GPT models
- ChromaDB for vector database
- Sentence Transformers for embedding models
- LangChain for text processing utilities

## References

- RAG Fundamentals and Advanced Techniques - freeCodeCamp.org
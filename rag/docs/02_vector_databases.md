# Vector Databases: The Storage Layer of RAG

## What is a Vector Database?

A vector database is a specialized database designed to store, index, and query high-dimensional vector embeddings efficiently. Unlike traditional relational databases that use exact match queries (WHERE id = 42), vector databases support semantic similarity search: given a query vector, find the k most similar vectors in the database.

This capability is fundamental to RAG systems, where retrieval means finding documents semantically similar to a user's question, even if they share no exact keywords.

## How Vector Search Works

### Approximate Nearest Neighbor (ANN)

Exact nearest neighbor search in high-dimensional spaces requires comparing the query vector against every stored vector — an O(N) operation that becomes impractically slow for millions of documents.

ANN algorithms trade a small accuracy loss for dramatic speed improvements. The most common approaches are:

**HNSW (Hierarchical Navigable Small World):** Builds a multi-layer graph where each layer contains a subset of vectors. Search starts at the top layer (sparse, fast) and progressively zooms in to the densest layer. HNSW offers excellent query speed and high recall. Used by Pinecone, Weaviate, and Qdrant.

**IVF (Inverted File Index):** Clusters vectors using k-means, then searches only the nearest cluster. FAISS uses IVF. Efficient for very large datasets but requires choosing the number of clusters carefully.

**PQ (Product Quantization):** Compresses vectors by dividing them into sub-vectors and quantizing each. Reduces memory footprint at the cost of recall accuracy. Often combined with IVF.

### Distance Metrics

Three common metrics for measuring vector similarity:

- **Cosine similarity:** Measures the angle between vectors. Values range from -1 to 1, where 1 means identical direction. Most commonly used for text embeddings because it is invariant to vector magnitude.
- **Dot product:** Proportional to cosine similarity when vectors are normalized. Faster to compute.
- **Euclidean distance (L2):** Measures geometric distance. Sensitive to vector magnitude, so normalization is typically required.

For most RAG applications, cosine similarity or dot product (on normalized embeddings) is appropriate.

## Comparison of Popular Vector Databases

### FAISS
Developed by Facebook AI Research, FAISS is an open-source library for efficient similarity search. It runs in-memory and does not provide a database server, REST API, or persistence out of the box.

**Strengths:**
- Extremely fast — optimized C++ with GPU support
- Mature, well-tested, widely used in research
- Flexible index types (Flat, IVF, HNSW, PQ and combinations)

**Weaknesses:**
- No built-in persistence (must serialize/deserialize manually)
- No metadata filtering without custom code
- Not suitable for production multi-tenant deployments

**Best for:** Prototyping, research, single-node applications, lab work.

### Chroma
Chroma is a lightweight, developer-friendly vector database written in Python with optional persistent storage.

**Strengths:**
- Simple API, minimal setup
- Persistent storage with SQLite backend
- Built-in metadata filtering
- Works well with LangChain and LlamaIndex

**Weaknesses:**
- Not designed for horizontal scaling
- Limited performance at very large scales (>10M vectors)

**Best for:** Small to medium projects, local development, rapid prototyping.

### Pinecone
Pinecone is a fully managed vector database offered as a cloud service.

**Strengths:**
- Zero infrastructure management
- Horizontal scaling
- Real-time index updates
- Supports metadata filtering

**Weaknesses:**
- Vendor lock-in
- Cost can be significant at scale
- Limited control over indexing parameters

**Best for:** Production deployments needing reliability without infrastructure overhead.

### Weaviate
Weaviate is an open-source vector database with support for hybrid search (combining vector and BM25 keyword search).

**Strengths:**
- Hybrid search out of the box
- Built-in vectorization modules (can embed during insertion)
- GraphQL API
- Multi-tenancy support

**Weaknesses:**
- Higher complexity than Chroma
- Resource-intensive

**Best for:** Production RAG systems needing hybrid search, multi-modal data.

### Qdrant
Qdrant is a high-performance open-source vector database written in Rust.

**Strengths:**
- Excellent performance (benchmarks consistently show top-tier speed)
- Rich filtering with payload support
- Built-in quantization
- REST and gRPC APIs

**Weaknesses:**
- Smaller community than Pinecone/Weaviate
- Documentation less mature

**Best for:** High-performance production deployments, self-hosted cloud.

## Metadata Filtering

A critical feature for production RAG is metadata filtering: retrieving only documents matching certain criteria before (or combined with) vector similarity search.

Example: "Only retrieve from documents uploaded after January 2025" or "Only retrieve from the 'finance' category."

Without metadata filtering, RAG systems may retrieve semantically similar but contextually irrelevant documents (e.g., a question about bank accounts matching chunks from a swimming manual).

## Hybrid Search

Hybrid search combines dense vector search with sparse keyword search (BM25). The intuition is that dense search excels at semantic similarity while sparse search excels at exact keyword matching. Together they are more robust.

Hybrid search is especially valuable for:
- Queries with rare technical terms or product names
- Queries where semantic similarity is misleading
- Multi-language document collections

The combination typically uses a Reciprocal Rank Fusion (RRF) algorithm to merge results from both search methods.

## Embedding Model Selection

The choice of embedding model significantly impacts retrieval quality. Key factors:

**Dimensionality:** Higher dimensions (1536 vs 384) capture more nuance but require more storage and compute.

**Domain specificity:** General embeddings work for most cases. Domain-specific models (e.g., BioBERT for medical) may improve performance for specialized corpora.

**Multilingual support:** Standard OpenAI embeddings work reasonably well for Vietnamese, but dedicated multilingual models like `intfloat/multilingual-e5-large` may provide better results for non-English queries.

**Context window:** Some embeddings support longer inputs (up to 8192 tokens), useful for longer chunk sizes.

For the labs in this course, `text-embedding-3-small` from OpenAI provides a good balance of quality and cost.

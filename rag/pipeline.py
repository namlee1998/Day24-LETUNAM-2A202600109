"""Simple RAG pipeline using LangChain + FAISS + OpenAI (cloud only, no local models)."""
import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

DOCS_PATH = Path(__file__).parent / "docs"
INDEX_PATH = Path(__file__).parent / "faiss_index"

RAG_PROMPT = PromptTemplate.from_template("""You are a helpful AI assistant. Use the following context to answer the question accurately and concisely. If the answer is not clearly in the context, say "I don't have enough information in my knowledge base to answer that."

Context:
{context}

Question: {question}

Answer:""")


def build_index(docs_path: str = str(DOCS_PATH), save_path: str = str(INDEX_PATH)):
    """Load docs, split, embed and save FAISS index."""
    loader = DirectoryLoader(docs_path, glob="**/*.md", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"})
    docs = loader.load()
    print(f"Loaded {len(docs)} documents")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50,
                                              separators=["\n\n", "\n", " ", ""])
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(save_path)
    print(f"Index saved to {save_path}")
    return db


def load_index(save_path: str = str(INDEX_PATH)):
    """Load existing FAISS index."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)


def get_rag_chain(db=None):
    """Build RetrievalQA chain."""
    if db is None:
        if INDEX_PATH.exists():
            db = load_index()
        else:
            db = build_index()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return chain, db


def query_rag(chain, question: str) -> tuple[str, list[str]]:
    """Run a question through the RAG pipeline. Returns (answer, contexts)."""
    result = chain.invoke({"query": question})
    answer = result["result"]
    contexts = [doc.page_content for doc in result["source_documents"]]
    return answer, contexts


def query_rag_v2(question: str, db=None, top_k: int = 5) -> tuple[str, list[str]]:
    """RAG with configurable top_k — used for Phase B comparison."""
    if db is None:
        db = load_index()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": top_k}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    result = chain.invoke({"query": question})
    return result["result"], [d.page_content for d in result["source_documents"]]


if __name__ == "__main__":
    print("Building RAG index...")
    db = build_index()
    chain, _ = get_rag_chain(db)
    test_q = "What is RAG and why is it important?"
    answer, contexts = query_rag(chain, test_q)
    print(f"\nQ: {test_q}")
    print(f"A: {answer}")
    print(f"\nContexts used: {len(contexts)}")

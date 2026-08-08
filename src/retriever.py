import chromadb
from src.embeddings import create_embeddings


def get_collection():
    client = chromadb.PersistentClient(path=".chroma")
    collection = client.get_or_create_collection(name="rag_pdf_chatbot")
    return collection


def add_chunks_to_db(chunks):
    collection = get_collection()
    embedder = create_embeddings()

    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    vectors = embedder.embed_documents(texts)

    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=vectors
    )

    return collection


def search_query(query, n_results=10):
    collection = get_collection()
    embedder = create_embeddings()
    query_vector = embedder.embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )

    return results
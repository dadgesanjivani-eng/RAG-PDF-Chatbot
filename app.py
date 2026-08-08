from src.loader import load_pdf
from src.embeddings import split_documents
from src.retriever import add_chunks_to_db, search_query
from src.chain import create_chain

# Load PDF
documents = load_pdf("data/CA1_CASE STUDY (1).pdf")

# Split PDF into chunks
chunks = split_documents(documents)

# Store chunks in Chroma
add_chunks_to_db(chunks)

print(f"Loaded {len(documents)} pages")
print(f"Created {len(chunks)} chunks")
print("Chunks saved to Chroma")

question = "What are the advantages or benefits of cloud computing such as scalability, flexibility, availability, cost efficiency, and resource utilization?"

results = search_query(question)

documents = results["documents"][0]

print("\n--- RETRIEVED CHUNKS ---")

for i, doc in enumerate(documents):
    print(f"\n--- CHUNK {i+1} ---")
    print(doc)

print("\n--- END CHUNKS ---")

context = "\n\n".join(documents)

chain = create_chain()

response = chain.invoke({
    "context": context,
    "question": question
})

print("\nQuestion:")
print(question)

print("\nAnswer:")
print(response.content)

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from loader import load_documents

def ingest_data():
    print("📖 Loading documents...")
    docs = load_documents()
    
    # Split text into chunks optimized for a small LLM context
    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=80)
    chunks = splitter.split_documents(docs)

    print(f"✂️ Created {len(chunks)} text chunks.")

    # Initialize local embedding model (runs on CPU)
    embeddings = HuggingFaceEmbeddings(
        model_name="C:/Users/Barat/OneDrive/Desktop/rag_llm project/teaching_robot/sentence-transformer/all-MiniLM-L6-v2/sentence-transformers_all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
        
    )

    # Build and save FAISS index
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local("vectorstore")
    print("✅ Vector database saved to /vectorstore")

if __name__ == "__main__":
    ingest_data()
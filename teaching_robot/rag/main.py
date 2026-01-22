from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from llm_config import load_local_llm, SYSTEM_PROMPT

def start_robot():
    # 1. Load Embeddings (must be same as ingestion)
    embeddings = HuggingFaceEmbeddings(model_name="C:/Users/Barat/OneDrive/Desktop/rag_llm project/teaching_robot/sentence-transformer/all-MiniLM-L6-v2/sentence-transformers_all-MiniLM-L6-v2")

    # 2. Load Vector Store
    try:
        db = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        print("❌ Error: Vectorstore not found. Run 'python -m rag.ingest' first.")
        return

    # 3. Setup Chain
    llm = load_local_llm()
    
    prompt_template = PromptTemplate(
        template=SYSTEM_PROMPT + "\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:",
        input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 1,"fetch_k":4}),
        chain_type_kwargs={"prompt": prompt_template,"verbose":False}
    )

    print("\n🤖 [TEACHING ROBOT ONLINE]")
    print("Ask me anything about your documents (Type 'exit' to stop)\n")

    while True:
        query = input("Student: ")
        if query.lower() in ["exit", "quit"]:
            break
        
        # Use .invoke() for 2026 LangChain compatibility
        response = qa_chain.invoke({"query": query})
        print(f"\nRobot: {response['result']}\n")
        
if __name__ == "__main__":
    start_robot()
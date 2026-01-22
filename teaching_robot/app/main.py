from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from llm import load_llm
from rag.retriever import get_retriever
from prompts import SYSTEM_PROMPT

def run():
    llm = load_llm()
    retriever = get_retriever()

    prompt = PromptTemplate(
        template=SYSTEM_PROMPT + """
        
        Context:
        {context}

        Question:
        {question}

        Answer:
        """,
        input_variables=["context", "question"]
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )

    print("🤖 Offline Teaching Robot Ready (type 'exit')")
    while True:
        q = input("\nYou: ")
        if q.lower() == "exit":
            break
        print("\nBot:", qa.run(q))

if __name__ == "__main__":
    run()
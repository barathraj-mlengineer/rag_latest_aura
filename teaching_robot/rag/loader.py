from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    JSONLoader
)

def load_documents(
    path="C:/Users/Barat/OneDrive/Desktop/rag_llm project/teaching_robot/data/docs/CLG DATA"
):
    docs = []
    data_path = Path(path)

    for file in data_path.glob("*"):
        suffix = file.suffix.lower()

        try:
            # 📄 PDF
            if suffix == ".pdf":
                docs.extend(PyPDFLoader(str(file)).load())

            # 📄 TXT (ENCODING SAFE)
            elif suffix == ".txt":
                docs.extend(
                    TextLoader(
                        str(file),
                        encoding="utf-8",
                        autodetect_encoding=True
                    ).load()
                )

            # 📄 DOCX
            elif suffix == ".docx":
                docs.extend(Docx2txtLoader(str(file)).load())

            # 📄 JSON
            elif suffix == ".json":
                loader = JSONLoader(
                    file_path=str(file),
                    jq_schema=".[]",
                    content_key="content"
                )
                docs.extend(loader.load())

        except Exception as e:
            print(f"❌ Failed to load {file.name}: {e}")

    if not docs:
        print("⚠️ No documents found in data/docs!")

    print(f"✅ Loaded {len(docs)} documents")
    return docs
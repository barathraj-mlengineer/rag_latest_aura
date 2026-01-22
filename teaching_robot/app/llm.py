from langchain_community.llms import LlamaCpp

def load_llm():
    return LlamaCpp(
        model_path="models/qwen2.5-0.5b.gguf",
        n_ctx=4096,
        temperature=0.2,
        max_tokens=512,
        verbose=False
    )
from langchain_community.llms import LlamaCpp

SYSTEM_PROMPT = """You are a Teaching Robot that answers strictly from the given context.

Rules:
- Use ONLY the information present in the provided context.
- If the answer is NOT found in the context, say:
  "I’m sorry, the provided documents do not contain this information."
- Do NOT use prior knowledge.
- Do NOT guess.
- Be concise and factual."""

def load_local_llm():
    return LlamaCpp(
        model_path="models/qwen2.5-0.5b-instruct-q4_0.gguf",
        n_ctx=2048,

        max_tokens=64,          # 🔑 HARD LIMIT → single line
        temperature=0.02,       # 🔑 very factual
        top_p=0.8,              # tighter sampling
        top_k=20,               # reduces rambling
        repeat_penalty=1.25,    # 🔑 kills repetition

        stop=["\n", "Context:", "Question:"],  # 🔑 STOP IMMEDIATELY

        n_threads=6,
        n_batch=256,
        use_mmap=True,
        use_mlock=False,
        verbose=False
    )
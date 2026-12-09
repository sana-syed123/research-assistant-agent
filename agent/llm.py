"""Creates the language model. Uses Groq if GROQ_API_KEY is set, otherwise Google Gemini."""
import os

from dotenv import load_dotenv

load_dotenv()


def get_llm():
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

    return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0, max_retries=2, timeout=60)

    if os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=os.getenv("MODEL_NAME", "gemini-3.5-flash-lite"))

    raise RuntimeError("No API key found. Copy .env.example to .env and add GROQ_API_KEY or GOOGLE_API_KEY.")


def text_of(response) -> str:
    """Get plain text from a model response (content can be a string or a list of parts)."""
    content = response.content
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else p.get("text", "") for p in content)
    return content
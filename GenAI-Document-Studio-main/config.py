import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=True)
else:
    load_dotenv(override=True)


class Settings:
    def __init__(self):
        self.BASE_DIR = BASE_DIR
        self.UPLOAD_DIR = str(BASE_DIR / "uploads")
        self.DATA_DIR = str(BASE_DIR / "data")

        self.OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.OPENAI_MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini").strip()

        self.LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true"
        self.LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()
        self.LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "GENAI_DOC_STUDIO").strip()
        self.LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip()

        self.llm_ready = bool(self.OPENROUTER_API_KEY)
        self.tracing_ready = bool(self.LANGSMITH_TRACING and self.LANGSMITH_API_KEY)

        os.makedirs(self.UPLOAD_DIR, exist_ok=True)
        os.makedirs(self.DATA_DIR, exist_ok=True)

    def reload(self):
        self.OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.OPENAI_MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini").strip()
        self.LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true"
        self.LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()
        self.LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "GENAI_DOC_STUDIO").strip()
        self.LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").strip()

        self.llm_ready = bool(self.OPENROUTER_API_KEY)
        self.tracing_ready = bool(self.LANGSMITH_TRACING and self.LANGSMITH_API_KEY)


settings = Settings()
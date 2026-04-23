# config.py

import os
from dotenv import load_dotenv


load_dotenv()

# Авторизационные параметры GigaChat
API_KEY = os.environ.get("GIGACHAT_API_KEY")
SCOPE = os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")

# URL'ы API
BASE_URL = os.environ.get("GIGACHAT_BASE_URL", "https://gigachat.devices.sberbank.ru/api/v1")
AUTH_URL = os.environ.get("GIGACHAT_AUTH_URL", "https://ngw.devices.sberbank.ru:9443/api/v2/oauth")
VERIFY_SSL = os.environ.get("GIGACHAT_VERIFY_SSL", "false").lower() == "true"

# Модели по умолчанию
CHAT_MODEL = os.environ.get("GIGACHAT_CHAT_MODEL", "GigaChat-2")
EMBEDDING_MODEL = os.environ.get("GIGACHAT_EMBEDDING_MODEL", "Embeddings")

# Параметры по умолчанию
DEFAULT_PARAMS = {
    "max_tokens": 100,
    "temperature": 0.7,
}
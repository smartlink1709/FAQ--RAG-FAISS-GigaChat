import httpx
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from uuid import uuid4

from config import API_KEY, AUTH_URL, BASE_URL, SCOPE, VERIFY_SSL


class GigaChatClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        auth_url: str,
        scope: str,
        verify_ssl: bool,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise RuntimeError(
                "GIGACHAT_API_KEY is not set. Please set it in your environment or in a .env file."
            )
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._auth_url = auth_url
        self._scope = scope
        self._verify_ssl = verify_ssl
        self._timeout = timeout
        self._access_token: str | None = None
        self._token_expires_at: datetime | None = None

    def _is_token_valid(self) -> bool:
        if not self._access_token or not self._token_expires_at:
            return False
        return datetime.now(timezone.utc) < self._token_expires_at

    def _ensure_access_token(self) -> str:
        if self._is_token_valid():
            return self._access_token or ""

        headers = {
            "Authorization": f"Basic {self._api_key}",
            "RqUID": str(uuid4()),
            "Content-Type": "application/x-www-form-urlencoded",
        }
        payload = {"scope": self._scope}
        with httpx.Client(timeout=self._timeout, verify=self._verify_ssl) as client:
            response = client.post(self._auth_url, headers=headers, data=payload)
            response.raise_for_status()
            data = response.json()

        token = data.get("access_token")
        if not token:
            raise RuntimeError("GigaChat auth failed: no access_token in response.")

        expires_at_ms = data.get("expires_at")
        if isinstance(expires_at_ms, (int, float)):
            expires_at = datetime.fromtimestamp(expires_at_ms / 1000, tz=timezone.utc)
        else:
            # Fallback: короткий TTL, чтобы переаутентифицироваться безопасно
            expires_at = datetime.now(timezone.utc) + timedelta(minutes=20)

        # Небольшой буфер перед истечением токена
        self._access_token = token
        self._token_expires_at = expires_at - timedelta(seconds=30)
        return token

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self._base_url}/{endpoint.lstrip('/')}"
        access_token = self._ensure_access_token()
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self._timeout, verify=self._verify_ssl) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()

    def embeddings(self, texts: List[str], model: str) -> List[List[float]]:
        payload = {"model": model, "input": texts}
        data = self._post("/embeddings", payload)
        return [item["embedding"] for item in data.get("data", [])]

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        data = self._post("/chat/completions", payload)
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("GigaChat returned empty completion response.")
        return choices[0]["message"]["content"]


def create_gigachat_client() -> GigaChatClient:
    return GigaChatClient(
        api_key=API_KEY,
        base_url=BASE_URL,
        auth_url=AUTH_URL,
        scope=SCOPE,
        verify_ssl=VERIFY_SSL,
    )
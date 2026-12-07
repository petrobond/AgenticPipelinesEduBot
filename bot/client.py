from __future__ import annotations

import httpx


class APIError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"API HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class APIClient:
    """Thin async client to the internal RAG API."""

    def __init__(self, base_url: str, token: str = "", timeout: float = 150.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    def _headers(self, user_id: int | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.token:
            headers["X-Internal-Token"] = self.token
        if user_id is not None:
            headers["X-User-Id"] = str(user_id)
        return headers

    async def _request(self, method: str, path: str, **kwargs) -> dict:
        response = await self._client.request(method, path, **kwargs)
        if response.status_code >= 400:
            raise APIError(response.status_code, response.text[:300])
        return response.json()

    async def health(self) -> dict:
        return await self._request("GET", "/health")

    async def ask(self, question: str, user_id: int, top_k: int | None = None) -> dict:
        payload: dict = {"question": question}
        if top_k:
            payload["top_k"] = top_k
        return await self._request(
            "POST", "/api/ask", json=payload, headers=self._headers(user_id)
        )

    async def search(
        self, query: str, user_id: int, top_k: int = 8, doc_id: str | None = None
    ) -> dict:
        payload: dict = {"query": query, "top_k": top_k}
        if doc_id:
            payload["doc_id"] = doc_id
        return await self._request(
            "POST", "/api/search", json=payload, headers=self._headers(user_id)
        )

    async def paper(self, doc_id: str, page: int = 0) -> dict:
        return await self._request(
            "GET", f"/api/paper/{doc_id}", params={"page": page}, headers=self._headers()
        )

    async def papers(self, key_only: bool = False) -> dict:
        return await self._request(
            "GET",
            "/api/papers",
            params={"key_only": key_only},
            headers=self._headers(),
        )

    async def stats(self) -> dict:
        return await self._request("GET", "/api/stats", headers=self._headers())

    async def close(self) -> None:
        await self._client.aclose()

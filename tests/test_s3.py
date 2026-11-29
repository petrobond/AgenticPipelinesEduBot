from __future__ import annotations

from app.config import Settings
from app.storage.s3 import S3Store


class FakeS3Client:
    def __init__(self) -> None:
        self.params: dict | None = None
        self.expires: int | None = None

    def generate_presigned_url(self, operation, Params, ExpiresIn):
        self.params = Params
        self.expires = ExpiresIn
        return "https://storage.example/presigned"


def make_store() -> tuple[S3Store, FakeS3Client]:
    settings = Settings(
        _env_file=None, s3_bucket="bucket", s3_access_key="key", s3_secret_key="secret"
    )
    store = S3Store(settings)
    fake = FakeS3Client()
    store._client = fake
    return store, fake


def test_presigned_url_is_inline_pdf_with_page_anchor() -> None:
    store, fake = make_store()
    url = store.url_for("2608.01955", 13)
    assert url == "https://storage.example/presigned#page=13"
    assert fake.params is not None
    assert fake.params["ResponseContentType"] == "application/pdf"
    assert fake.params["ResponseContentDisposition"].startswith("inline;")
    assert "2608.01955.pdf" in fake.params["ResponseContentDisposition"]
    assert fake.params["Key"] == "papers/2608.01955.pdf"
    assert fake.expires == 604800


def test_disabled_s3_returns_empty_url() -> None:
    store = S3Store(Settings(_env_file=None))
    assert store.url_for("2608.01955", 1) == ""

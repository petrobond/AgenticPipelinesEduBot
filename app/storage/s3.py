from __future__ import annotations

from pathlib import Path

from app.config import Settings


class S3Store:
    """Presigned links to source PDFs that open inline at the cited page.

    Adapted from gostrag; the presigned request overrides Content-Type and
    Content-Disposition so browsers render the PDF instead of downloading it.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = settings.s3_enabled
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import boto3
            from botocore.client import Config

            self._client = boto3.client(
                "s3",
                endpoint_url=self.settings.s3_endpoint,
                aws_access_key_id=self.settings.s3_access_key,
                aws_secret_access_key=self.settings.s3_secret_key,
                region_name=self.settings.s3_region,
                config=Config(
                    signature_version="s3v4",
                    connect_timeout=5,
                    read_timeout=15,
                    retries={"max_attempts": 2},
                ),
            )
        return self._client

    def key_for(self, doc_id: str) -> str:
        return f"{self.settings.s3_prefix}{doc_id}.pdf"

    def upload_file(self, path: Path, doc_id: str) -> str:
        key = self.key_for(doc_id)
        self.client.upload_file(
            str(path),
            self.settings.s3_bucket,
            key,
            ExtraArgs={
                "ContentType": "application/pdf",
                "ContentDisposition": f'inline; filename="{doc_id}.pdf"',
            },
        )
        return key

    def url_for(self, doc_id: str, page: int = 0, expires: int | None = None) -> str:
        if not self.enabled:
            return ""
        url = self.client.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": self.settings.s3_bucket,
                "Key": self.key_for(doc_id),
                "ResponseContentType": "application/pdf",
                "ResponseContentDisposition": f'inline; filename="{doc_id}.pdf"',
            },
            ExpiresIn=expires or self.settings.s3_presign_ttl_sec,
        )
        return f"{url}#page={page}" if page else url

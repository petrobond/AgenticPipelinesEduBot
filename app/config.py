from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_ids(raw: str) -> set[int]:
    return {int(item) for item in raw.replace(" ", "").split(",") if item.strip().isdigit()}


class Settings(BaseSettings):
    """Application settings (env vars, then .env / deploy/.env)."""

    model_config = SettingsConfigDict(
        env_file=(".env", "deploy/.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Application
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_file: str = Field(default="", alias="LOG_FILE")
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8001, alias="API_PORT")
    api_version: str = Field(default="1", alias="API_VERSION")
    internal_api_token: str = Field(default="", alias="INTERNAL_API_TOKEN")
    ask_api_url: str = Field(default="http://127.0.0.1:8001", alias="ASK_API_URL")
    bot_request_timeout_sec: int = Field(default=150, alias="BOT_REQUEST_TIMEOUT_SEC")

    # Corpus / index
    data_source_dir: str = Field(default="data/source", alias="DATA_SOURCE_DIR")
    data_index_dir: str = Field(default="data/index", alias="DATA_INDEX_DIR")
    corpus_ids_path: str = Field(default="corpus/ids.txt", alias="CORPUS_IDS_PATH")
    corpus_version: str = Field(default="", alias="CORPUS_VERSION")
    translation_cache_path: str = Field(default="", alias="TRANSLATION_CACHE_PATH")

    # Retrieval
    chunk_size: int = Field(default=1200, ge=300, le=4000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, ge=0, le=1000, alias="CHUNK_OVERLAP")
    bm25_top_k: int = Field(default=40, ge=1, le=200, alias="BM25_TOP_K")
    dense_top_k: int = Field(default=40, ge=1, le=200, alias="DENSE_TOP_K")
    retrieval_top_k: int = Field(default=8, ge=1, le=50, alias="RETRIEVAL_TOP_K")
    max_top_k: int = Field(default=20, ge=1, le=50, alias="MAX_TOP_K")
    rrf_k: int = Field(default=60, ge=1, alias="RRF_K")
    min_rrf_score: float = Field(default=0.0, alias="MIN_RRF_SCORE")
    context_max_chunks: int = Field(default=14, ge=1, le=24, alias="CONTEXT_MAX_CHUNKS")
    context_max_chars: int = Field(default=30000, ge=2000, alias="CONTEXT_MAX_CHARS")
    max_chunks_per_doc: int = Field(default=3, ge=1, le=10, alias="MAX_CHUNKS_PER_DOC")

    # Curated term senses (broad-term questions)
    term_catalog_path: str = Field(default="corpus/terms.yaml", alias="TERM_CATALOG_PATH")
    term_catalog_enabled: bool = Field(default=True, alias="TERM_CATALOG_ENABLED")
    term_graph_path: str = Field(default="", alias="TERM_GRAPH_PATH")
    term_graph_enabled: bool = Field(default=False, alias="TERM_GRAPH_ENABLED")

    # Curated key papers catalog (full corpus list and /papers key)
    key_papers_path: str = Field(default="corpus/key_papers.yaml", alias="KEY_PAPERS_PATH")
    key_papers_enabled: bool = Field(default=True, alias="KEY_PAPERS_ENABLED")

    # Multi-query retrieval for broad questions
    multi_query_enabled: bool = Field(default=True, alias="MULTI_QUERY_ENABLED")
    multi_query_max: int = Field(default=3, ge=2, le=4, alias="MULTI_QUERY_MAX")
    multi_query_min_chars: int = Field(default=120, ge=0, alias="MULTI_QUERY_MIN_CHARS")
    multi_query_weights: str = Field(default="1.0,0.3,0.3", alias="MULTI_QUERY_WEIGHTS")
    multi_query_cache_path: str = Field(default="", alias="MULTI_QUERY_CACHE_PATH")
    multi_query_primary_prefix: int = Field(
        default=5, ge=0, le=10, alias="MULTI_QUERY_PRIMARY_PREFIX"
    )
    multi_query_profile_weights: str = Field(
        default="1.0,0.7,0.7", alias="MULTI_QUERY_PROFILE_WEIGHTS"
    )
    multi_query_profile_max_per_doc: int = Field(
        default=2, ge=1, le=10, alias="MULTI_QUERY_PROFILE_MAX_PER_DOC"
    )
    multi_query_profile_primary_prefix: int = Field(
        default=5, ge=0, le=10, alias="MULTI_QUERY_PROFILE_PRIMARY_PREFIX"
    )

    # Absence claims must be verified by a targeted probe before being trusted
    absence_check_enabled: bool = Field(default=True, alias="ABSENCE_CHECK_ENABLED")
    absence_probe_top_k: int = Field(default=24, ge=5, le=100, alias="ABSENCE_PROBE_TOP_K")
    absence_probe_min_dense_score: float = Field(
        default=0.52, ge=0.0, le=1.0, alias="ABSENCE_PROBE_MIN_DENSE_SCORE"
    )
    absence_retry_max: int = Field(default=1, ge=0, le=2, alias="ABSENCE_RETRY_MAX")

    # Embeddings
    embedding_provider: str = Field(default="cloudru", alias="EMBEDDING_PROVIDER")
    cloudru_api_key: str = Field(default="", alias="CLOUDRU_API_KEY")
    cloudru_base_url: str = Field(
        default="https://foundation-models.api.cloud.ru/v1", alias="CLOUDRU_BASE_URL"
    )
    cloudru_embedding_model: str = Field(default="BAAI/bge-m3", alias="CLOUDRU_EMBEDDING_MODEL")
    cloudru_embedding_dim: int = Field(default=1024, alias="CLOUDRU_EMBEDDING_DIM")
    cloudru_batch_size: int = Field(default=16, alias="CLOUDRU_BATCH_SIZE")
    cloudru_timeout_sec: int = Field(default=60, alias="CLOUDRU_TIMEOUT_SEC")
    cloudru_max_retries: int = Field(default=3, alias="CLOUDRU_MAX_RETRIES")

    # GigaChat
    gigachat_credentials: str = Field(
        default="",
        validation_alias=AliasChoices("GIGACHAT_CREDENTIALS", "GIGACHAT_API_KEY"),
    )
    gigachat_scope: str = Field(default="GIGACHAT_API_PERS", alias="GIGACHAT_SCOPE")
    gigachat_base_url: str = Field(default="https://api.giga.chat/v1", alias="GIGACHAT_BASE_URL")
    gigachat_auth_url: str = Field(
        default="https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
        alias="GIGACHAT_AUTH_URL",
    )
    gigachat_ca_bundle: str = Field(default="", alias="GIGACHAT_CA_BUNDLE")
    gigachat_model_ultra: str = Field(default="GigaChat-3-Ultra", alias="GIGACHAT_MODEL_ULTRA")
    gigachat_model_pro: str = Field(default="GigaChat-2-Pro", alias="GIGACHAT_MODEL_PRO")
    gigachat_model_lite: str = Field(default="GigaChat-2", alias="GIGACHAT_MODEL_LITE")
    llm_timeout_sec: int = Field(default=90, alias="LLM_TIMEOUT_SEC")
    llm_max_attempts: int = Field(default=2, ge=1, le=5, alias="LLM_MAX_ATTEMPTS")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.0, alias="LLM_TEMPERATURE")
    answer_max_tokens: int = Field(default=1600, ge=256, le=8192, alias="ANSWER_MAX_TOKENS")
    translate_max_tokens: int = Field(default=200, ge=32, le=1024, alias="TRANSLATE_MAX_TOKENS")

    # DeepSeek judge (eval only)
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    deepseek_model: str = Field(default="deepseek-flash", alias="DEEPSEEK_MODEL")
    deepseek_timeout_sec: int = Field(default=120, ge=10, alias="DEEPSEEK_TIMEOUT_SEC")
    judge_max_tokens: int = Field(default=8000, ge=256, le=8192, alias="JUDGE_MAX_TOKENS")

    # Telegram
    telegram_bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")
    telegram_user_ids: str = Field(default="", alias="TELEGRAM_USER_IDS")
    telegram_admin_ids: str = Field(default="", alias="TELEGRAM_ADMIN_IDS")

    # S3 / Object Storage
    s3_endpoint: str = Field(default="https://storage.yandexcloud.net", alias="S3_ENDPOINT")
    s3_bucket: str = Field(default="", alias="S3_BUCKET")
    s3_access_key: str = Field(default="", alias="S3_ACCESS_KEY")
    s3_secret_key: str = Field(default="", alias="S3_SECRET_KEY")
    s3_region: str = Field(default="ru-central1", alias="S3_REGION")
    s3_prefix: str = Field(default="papers/", alias="S3_PREFIX")
    s3_presign_ttl_sec: int = Field(default=604800, alias="S3_PRESIGN_TTL_SEC")

    # Limits
    hourly_questions_per_user: int = Field(default=30, alias="HOURLY_QUESTIONS_PER_USER")
    daily_questions_per_user: int = Field(default=200, alias="DAILY_QUESTIONS_PER_USER")

    @property
    def source_path(self) -> Path:
        return Path(self.data_source_dir)

    @property
    def index_path(self) -> Path:
        return Path(self.data_index_dir)

    @property
    def ids_path(self) -> Path:
        return Path(self.corpus_ids_path)

    @property
    def allowed_user_ids(self) -> set[int]:
        return _parse_ids(self.telegram_user_ids)

    @property
    def admin_user_ids(self) -> set[int]:
        return _parse_ids(self.telegram_admin_ids) or self.allowed_user_ids

    @property
    def s3_enabled(self) -> bool:
        return bool(self.s3_bucket and self.s3_access_key and self.s3_secret_key)

    @property
    def translation_cache_file(self) -> Path:
        if self.translation_cache_path:
            return Path(self.translation_cache_path)
        return self.index_path / "translation_cache.json"

    @property
    def key_papers_file(self) -> Path:
        return Path(self.key_papers_path)

    @property
    def multi_query_weights_list(self) -> list[float]:
        return self._parse_weights(self.multi_query_weights)

    @property
    def multi_query_profile_weights_list(self) -> list[float]:
        return self._parse_weights(self.multi_query_profile_weights)

    @staticmethod
    def _parse_weights(raw: str) -> list[float]:
        values: list[float] = []
        for item in raw.split(","):
            try:
                values.append(float(item.strip()))
            except ValueError:
                continue
        return values or [1.0]

    @property
    def multi_query_cache_file(self) -> Path:
        if self.multi_query_cache_path:
            return Path(self.multi_query_cache_path)
        return self.index_path / "query_plan_cache.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

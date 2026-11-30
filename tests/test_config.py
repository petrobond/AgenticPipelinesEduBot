from __future__ import annotations

from app.config import Settings


def make_settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_allowed_and_admin_ids() -> None:
    settings = make_settings(telegram_user_ids="111, 222,abc")
    assert settings.allowed_user_ids == {111, 222}
    assert settings.admin_user_ids == {111, 222}


def test_admin_ids_override() -> None:
    settings = make_settings(telegram_user_ids="111", telegram_admin_ids="999")
    assert settings.allowed_user_ids == {111}
    assert settings.admin_user_ids == {999}


def test_s3_disabled_without_keys() -> None:
    assert not make_settings(s3_bucket="b").s3_enabled
    assert make_settings(s3_bucket="b", s3_access_key="a", s3_secret_key="s").s3_enabled


def test_defaults_are_sane() -> None:
    settings = make_settings()
    assert settings.retrieval_top_k == 8
    assert settings.rrf_k == 60
    assert settings.chunk_overlap < settings.chunk_size
    assert settings.translation_cache_file.name == "translation_cache.json"



def test_term_catalog_and_deepseek_defaults() -> None:
    settings = make_settings()
    assert settings.term_catalog_path == "corpus/terms.yaml"
    assert settings.term_catalog_enabled is True
    assert settings.term_graph_enabled is False
    assert settings.multi_query_profile_weights_list == [1.0, 0.7, 0.7]
    assert settings.multi_query_profile_max_per_doc == 2
    assert settings.deepseek_model == "deepseek-flash"
    assert settings.deepseek_base_url.startswith("https://api.deepseek.com")
    assert settings.judge_max_tokens >= 512
    assert settings.deepseek_api_key == ""


def test_retrieval_defaults_for_multi_query_and_absence() -> None:
    settings = make_settings()
    assert settings.context_max_chunks == 14
    assert settings.max_chunks_per_doc == 3
    assert settings.multi_query_enabled is True
    assert settings.multi_query_weights_list == [1.0, 0.3, 0.3]
    assert settings.multi_query_primary_prefix == 5
    assert settings.multi_query_cache_file.name == "query_plan_cache.json"
    assert settings.absence_check_enabled is True
    assert 0.0 < settings.absence_probe_min_dense_score <= 1.0

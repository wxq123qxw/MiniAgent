"""**副轨 B 的后端解析**（LG1 / LG2）：不设 ``DEEPSEEK_BASE_URL`` 也能跑。

被锁的坑（阶段 1 实测）：LG1 / LG2 的 ``config_from_contract`` 只认
``DEEPSEEK_BASE_URL``，缺该变量时 ``base_url`` 为空 → ``ChatOpenAI`` 落到
OpenAI 官方端点 → 每条 item 都 ``llm_error``（45/45 全灭）。

本文件锁住两件事：

1. **副轨 B** 的 ``base_url`` / ``model`` / ``api_key_env`` 与 MiniAgent 自己的
   :func:`miniagent.llm.client.backend_from_tracks` **同源**（同一条
   ``configs/tracks.yaml`` 语义），**不需要** ``DEEPSEEK_BASE_URL``；
2. **主轨 A 的行为不变**：仍读 ``P2_VLLM_BASE_URL`` / ``P2_VLLM_MODEL`` /
   ``P2_VLLM_API_KEY``。

**全部离线**：只构造配置，不连任何端点、不读任何凭证值。
"""
from __future__ import annotations

import os
from pathlib import Path

from lgbaseline.lg1 import config_from_contract, load_contract, resolve_track_endpoint
from miniagent.llm.client import backend_from_tracks

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _without_deepseek_env(monkeypatch) -> None:
    """把 ``DEEPSEEK_BASE_URL`` 从环境里摘掉（模拟「用户没设这个变量」）。"""
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)


# ------------------------------------------------------------------ 副轨 B
def test_trackB_resolves_backend_without_deepseek_base_url(monkeypatch) -> None:
    """**不设** ``DEEPSEEK_BASE_URL`` 也能拿到正确的 B 轨后端。"""
    _without_deepseek_env(monkeypatch)
    base_url, model, api_key_env = resolve_track_endpoint(track="trackB")
    backend = backend_from_tracks("B")
    assert base_url == backend.base_url == "https://api.deepseek.com"
    assert model == backend.model == "deepseek-v4-pro"
    assert api_key_env == backend.api_key_env == "DEEPSEEK_API_KEY"


def test_trackB_config_from_contract_matches_backend_from_tracks(monkeypatch) -> None:
    """``config_from_contract(track="trackB")`` 与 MiniAgent 的 B 轨后端**同源**。"""
    _without_deepseek_env(monkeypatch)
    cfg = config_from_contract(
        role="solver_words", task_kind="task1", seed=None, track="trackB"
    )
    backend = backend_from_tracks("B")
    assert cfg.base_url == backend.base_url
    assert cfg.model == backend.model
    assert cfg.api_key_env == backend.api_key_env
    assert cfg.provider == "deepseek"


def test_trackB_keeps_explicit_overrides(monkeypatch) -> None:
    """显式入参仍优先于环境变量与默认值（不改调用方语义）。"""
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.invalid/v1")
    base_url, _model, _key = resolve_track_endpoint(
        track="trackB", base_url="https://explicit.invalid/v1"
    )
    assert base_url == "https://explicit.invalid/v1"
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)


def test_trackB_env_base_url_is_still_honored_when_set(monkeypatch) -> None:
    """环境变量若存在仍然生效（只是**不再是必需品**）。"""
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://from-env.invalid/v1")
    base_url, _model, _key = resolve_track_endpoint(track="trackB")
    assert base_url == "https://from-env.invalid/v1"


# ------------------------------------------------------------------ 主轨 A
def test_trackA_behavior_is_unchanged(monkeypatch) -> None:
    """A 轨仍走 ``P2_VLLM_*``；不设任何环境变量时 base_url 为空（与改前一致）。"""
    monkeypatch.delenv("P2_VLLM_BASE_URL", raising=False)
    monkeypatch.delenv("P2_VLLM_MODEL", raising=False)
    base_url, model, api_key_env = resolve_track_endpoint(track="trackA")
    assert base_url == ""
    assert model == "qwen2.5-7b"
    assert api_key_env == "P2_VLLM_API_KEY"

    monkeypatch.setenv("P2_VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("P2_VLLM_MODEL", "qwen2.5-7b")
    base_url, model, _key = resolve_track_endpoint(track="trackA")
    assert base_url == "http://127.0.0.1:8000/v1"
    assert model == "qwen2.5-7b"


def test_trackA_config_from_contract_unchanged(monkeypatch) -> None:
    """A 轨的 ``config_from_contract`` 与契约里的采样/预算一致，且**不读** DeepSeek 变量。"""
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    contract = load_contract()
    cfg = config_from_contract(
        role="solver_words", task_kind="task1", seed=20261101, track="trackA"
    )
    assert cfg.base_url == os.environ.get("P2_VLLM_BASE_URL", "")
    assert cfg.api_key_env == "P2_VLLM_API_KEY"
    assert cfg.model == contract["model"]["trackA"]
    assert cfg.temperature == contract["sampling"]["trackA"]["temperature"]

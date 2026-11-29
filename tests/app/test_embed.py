import pytest

from app.embed import LocalEmbedder, OpenAIEmbedder, default_embedder


def test_without_a_key_the_local_model_is_used(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("BOILERVEC_EMBEDDER", raising=False)
    embedder = default_embedder()
    assert isinstance(embedder, LocalEmbedder)
    assert (embedder.name, embedder.dim) == ("local", 256)


def test_with_a_key_openai_is_used(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.delenv("BOILERVEC_EMBEDDER", raising=False)
    embedder = default_embedder()
    assert isinstance(embedder, OpenAIEmbedder)
    assert (embedder.name, embedder.dim) == ("openai", 512)


def test_the_environment_can_force_the_local_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("BOILERVEC_EMBEDDER", "local")
    assert isinstance(default_embedder(), LocalEmbedder)


def test_unknown_embedder_names_are_rejected(monkeypatch):
    monkeypatch.setenv("BOILERVEC_EMBEDDER", "gpt-9000")
    with pytest.raises(ValueError, match="BOILERVEC_EMBEDDER"):
        default_embedder()

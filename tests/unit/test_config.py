from researchmind.utils.config import expand_env, load_yaml


def test_expand_env(monkeypatch):
    monkeypatch.setenv("RM_X", "abc")
    monkeypatch.delenv("RM_MISSING", raising=False)
    assert expand_env({"a": "${RM_X}/y", "b": ["${RM_MISSING:-dflt}"]}) == {
        "a": "abc/y", "b": ["dflt"]}


def test_shipped_configs_load():
    for name in ("models", "retrieval", "agents", "experiments"):
        assert isinstance(load_yaml(name), dict)
    assert "openai" in load_yaml("models")["providers"]

from pathlib import Path

from krd_ai.model import ModelConfig


def test_project_model_config_loads():
    config_path = Path(__file__).parents[1] / "config" / "model.yaml"
    config = ModelConfig.from_yaml(config_path)

    assert config.vocab_size == 8192
    assert config.hidden_size == 256
    assert config.num_layers == 4
    assert config.num_heads == 4
    assert config.context_length == 256

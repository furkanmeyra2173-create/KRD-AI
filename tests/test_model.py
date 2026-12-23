import torch

from krd_ai.model import KRDTransformer, ModelConfig, count_parameters


def tiny_config():
    return ModelConfig(
        vocab_size=128,
        context_length=32,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        intermediate_size=128,
        dropout=0.0,
    )


def test_forward_shapes_and_loss():
    model = KRDTransformer(tiny_config())
    tokens = torch.randint(0, 128, (2, 16))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 16, 128)
    assert loss is not None
    assert torch.isfinite(loss)


def test_backward_produces_gradients():
    model = KRDTransformer(tiny_config())
    tokens = torch.randint(0, 128, (2, 12))
    _, loss = model(tokens, tokens)
    assert loss is not None
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_generation_length():
    model = KRDTransformer(tiny_config())
    prompt = torch.randint(0, 128, (1, 5))
    result = model.generate(prompt, max_new_tokens=4)
    assert result.shape == (1, 9)


def test_embedding_weights_are_tied():
    model = KRDTransformer(tiny_config())
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()


def test_parameter_count_is_positive():
    assert count_parameters(KRDTransformer(tiny_config())) > 0

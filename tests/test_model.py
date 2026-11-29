
from src.model import build_model


def test_model_creation():
    model = build_model()

    assert model is not None
    assert model.hidden_layer_sizes == (16, 8)
    assert model.activation == "relu"
    assert model.max_iter == 500

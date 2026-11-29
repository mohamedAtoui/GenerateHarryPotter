import pytest
import torch

from char_rnn import CharacterGRU, prepare, sample, train


def test_vocabulary_uses_only_training_text():
    _, validation, characters, _ = prepare(
        "abc" * 300 + "Z" * 99,
        8,
    )
    assert "Z" not in characters
    assert (validation == 0).any()


def test_causality():
    torch.manual_seed(1)
    model = CharacterGRU(6, 8)
    a, _ = model(torch.tensor([[1, 2, 3, 4]]))
    b, _ = model(torch.tensor([[1, 2, 5, 5]]))
    torch.testing.assert_close(a[:, :2], b[:, :2])


def test_train_checkpoint_and_seeded_sampling(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text("a small original test sentence. " * 40)
    report = train(path, tmp_path / "run", steps=2, length=8)
    saved = torch.load(tmp_path / "run/checkpoint.pt", weights_only=True)
    model = CharacterGRU(len(saved["characters"]))
    model.load_state_dict(saved["state_dict"])
    assert report["history"][-1]["validation_tokens"] > 0
    assert sample(model, saved["characters"], "a", count=20) == sample(
        model, saved["characters"], "a", count=20
    )
    with pytest.raises(ValueError):
        sample(model, saved["characters"], "a", temperature=0)

"""A character-level GRU lesson with a frozen temporal validation segment."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


class CharacterGRU(nn.Module):
    def __init__(self, vocabulary, hidden=96):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 32)
        self.recurrent = nn.GRU(32, hidden, batch_first=True)
        self.output = nn.Linear(hidden, vocabulary)

    def forward(self, tokens, state=None):
        values, state = self.recurrent(self.embedding(tokens), state)
        return self.output(values), state


def prepare(text, length):
    split = int(0.9 * len(text))
    if min(split, len(text) - split) < length + 1:
        raise ValueError("Both text partitions need more than one sequence")
    # Index zero represents validation/prompt characters unseen in training.
    characters = ["<UNK>"] + sorted(set(text[:split]))
    ids = {character: i for i, character in enumerate(characters)}

    def encode(value):
        return torch.tensor([ids.get(character, 0) for character in value], dtype=torch.long)

    return encode(text[:split]), encode(text[split:]), characters, split


@torch.no_grad()
def validation_loss(model, tokens, length):
    model.eval()
    loss, count = 0.0, 0
    for start in range(0, len(tokens) - length, length):
        x, y = tokens[start : start + length], tokens[start + 1 : start + length + 1]
        logits, _ = model(x[None])
        loss += nn.functional.cross_entropy(logits[0], y, reduction="sum").item()
        count += len(y)
    return loss / count, count


@torch.no_grad()
def sample(model, characters, prompt, temperature=0.8, count=200, seed=42):
    if temperature <= 0 or count < 0 or not prompt:
        raise ValueError("Use a nonempty prompt, positive temperature and nonnegative count")
    model.eval()
    ids = {character: i for i, character in enumerate(characters)}
    tokens = torch.tensor([[ids.get(character, 0) for character in prompt]])
    state = None
    generated = prompt
    rng = torch.Generator().manual_seed(seed)
    for _ in range(count):
        logits, state = model(tokens, state)
        logits = logits[:, -1].clone() / temperature
        logits[:, 0] = float("-inf")
        tokens = torch.multinomial(logits.softmax(-1), 1, generator=rng)
        generated += characters[tokens.item()]
    return generated


def train(path, output, steps=1000, seed=42, length=64):
    if steps < 1 or length < 1:
        raise ValueError("steps and sequence length must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    text = path.read_text()
    training, validation, characters, split = prepare(text, length)
    model = CharacterGRU(len(characters))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    history = []
    for step in range(1, steps + 1):
        model.train()
        starts = torch.randint(len(training) - length, (16,))
        x = torch.stack([training[i : i + length] for i in starts])
        y = torch.stack([training[i + 1 : i + length + 1] for i in starts])
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, len(characters)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            valid, count = validation_loss(model, validation, length)
            history.append(
                {
                    "step": step,
                    "training_batch_nll": loss.item(),
                    "validation_nll": valid,
                    "validation_tokens": count,
                }
            )
    config = {
        "steps": steps,
        "seed": seed,
        "sequence_length": length,
        "batch_size": 16,
        "lr": 0.003,
        "hidden": 96,
        "embedding": 32,
        "clip": 1.0,
    }
    report = {
        "config": config,
        "text_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "characters": len(text),
        "split_index": split,
        "validation_unknown_characters": int((validation == 0).sum()),
        "torch_version": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
        "samples": [
            {
                "temperature": t,
                "seed": seed,
                "prompt": "Alice ",
                "text": sample(model, characters, "Alice ", t, seed=seed),
            }
            for t in [0.5, 0.9, 1.2]
        ],
        "evaluation": "last 10% of this book; no independent corpus or checkpoint selection",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(
        {"state_dict": model.state_dict(), "characters": characters, "config": config},
        output / "checkpoint.pt",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("text", type=Path)
    fit.add_argument("--output", type=Path, default=Path("outputs/alice"))
    fit.add_argument("--steps", type=int, default=1000)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--length", type=int, default=64)
    generate = commands.add_parser("sample")
    generate.add_argument("checkpoint", type=Path)
    generate.add_argument("--prompt", default="Alice ")
    generate.add_argument("--temperature", type=float, default=0.9)
    generate.add_argument("--characters", type=int, default=200)
    generate.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "train":
        result = train(args.text, args.output, args.steps, args.seed, args.length)
        print(json.dumps(result, indent=2))
    else:
        torch.set_num_threads(1)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = CharacterGRU(len(checkpoint["characters"]), checkpoint["config"]["hidden"])
        model.load_state_dict(checkpoint["state_dict"])
        print(
            sample(
                model,
                checkpoint["characters"],
                args.prompt,
                args.temperature,
                args.characters,
                args.seed,
            )
        )


if __name__ == "__main__":
    main()

import torch
from torch import nn


def main() -> None:
    torch.manual_seed(42)
    item_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)

    model = nn.Sequential(
        nn.Embedding(num_embeddings=4, embedding_dim=3),
        nn.Linear(in_features=3, out_features=1),
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with torch.no_grad():
        vectors = model[0](item_ids)
        raw_predictions = model(item_ids)
        initial_predictions = raw_predictions.squeeze(-1)
        initial_loss = criterion(initial_predictions, targets).item()

    print("IDs shape:", tuple(item_ids.shape))
    print("Embedding shape:", tuple(vectors.shape))
    print("Linear output shape:", tuple(raw_predictions.shape))
    print("Predictions shape:", tuple(initial_predictions.shape))
    print("Targets:", targets.tolist())
    print("Initial predictions:", initial_predictions.tolist())
    print(f"Initial loss: {initial_loss:.6f}")
    print("Embedding weights require grad:", model[0].weight.requires_grad)
    print("Gradient before backward:", model[0].weight.grad)

    model.train()
    for step in range(1, 101):
        optimizer.zero_grad(set_to_none=True)
        predictions = model(item_ids).squeeze(-1)
        loss = criterion(predictions, targets)
        loss.backward()

        if step == 1:
            before = model[0].weight.detach().clone()
            gradient = model[0].weight.grad.detach().clone()
            print(f"First parameter before step: {before[0, 0].item():.6f}")
            print(f"Its gradient: {gradient[0, 0].item():.6f}")

        optimizer.step()

        if step == 1:
            after = model[0].weight.detach().clone()
            expected = before - 0.1 * gradient
            print(f"First parameter after step: {after[0, 0].item():.6f}")
            print("SGD update matches formula:", torch.allclose(after, expected))
            print("Embedding changed:", not torch.equal(before, after))

        if step in (1, 10, 50, 100):
            print(f"step={step:3d} loss_before_update={loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        final_predictions = model(item_ids).squeeze(-1)
        final_loss = criterion(final_predictions, targets).item()

    print("Final predictions:", final_predictions.tolist())
    print(f"Final loss: {final_loss:.6f}")
    print("Loss decreased:", final_loss < initial_loss)


if __name__ == "__main__":
    main()
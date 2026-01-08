import torch
import typer
from torch import nn, optim
from torch.utils.data import DataLoader

from data import corrupt_mnist
from model import MyAwesomeModel

app = typer.Typer()


def _accuracy(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            # ensure flat (B, 784)
            images = images.view(images.shape[0], -1)

            logps = model(images)            # model returns LogSoftmax
            ps = torch.exp(logps)
            preds = ps.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.numel()

    model.train()
    return correct / total


@app.command()
def train(
    lr: float = 1e-3,
    epochs: int = 5,
    batch_size: int = 64,
    model_checkpoint: str = "model.pth",
) -> None:
    """Train a model on CorruptMNIST."""
    print("Training day and night")
    print(lr)

    model = MyAwesomeModel()
    train_set, test_set = corrupt_mnist()

    trainloader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_set, batch_size=batch_size)

    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    for e in range(epochs):
        running_loss = 0.0
        model.train()

        for images, labels in trainloader:
            images = images.view(images.shape[0], -1)

            optimizer.zero_grad()
            logps = model(images)
            loss = criterion(logps, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        acc = _accuracy(model, testloader)
        print(
            f"Epoch {e+1}/{epochs}.. "
            f"loss: {running_loss/len(trainloader):.3f}.. "
            f"test acc: {acc*100:.2f}%"
        )

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), model_checkpoint)

    print(f"Best test accuracy: {best_acc*100:.2f}%")
    print(f"Saved best weights to: {model_checkpoint}")


@app.command()
def evaluate(model_checkpoint: str) -> None:
    """Evaluate a trained model."""
    print("Evaluating like my life depends on it")
    print(model_checkpoint)

    model = MyAwesomeModel()
    _, test_set = corrupt_mnist()
    testloader = DataLoader(test_set, batch_size=64)

    ckpt = torch.load(model_checkpoint)

    # supports either: state_dict (recommended) OR a fully saved model
    if isinstance(ckpt, dict):
        model.load_state_dict(ckpt)
    else:
        model = ckpt

    acc = _accuracy(model, testloader)
    print(f"Test accuracy: {acc*100:.2f}%")


if __name__ == "__main__":
    app()

import torch
from torch.utils.data import TensorDataset


DATA_PATH = "/home/tero/S1_dev_env/my_project/s1_development_environment/exercise_files/final_exercise/corruptmnist_v1"


def corrupt_mnist(data_path: str = DATA_PATH):
    """Return train/test TensorDataset for corrupt MNIST (loaded via torch.load)."""
    train_images, train_targets = [], []
    for i in range(6):
        train_images.append(torch.load(f"{data_path}/train_images_{i}.pt"))
        train_targets.append(torch.load(f"{data_path}/train_target_{i}.pt"))

    train_images = torch.cat(train_images).float()
    train_targets = torch.cat(train_targets).long()

    test_images = torch.load(f"{data_path}/test_images.pt").float()
    test_targets = torch.load(f"{data_path}/test_target.pt").long()

    # Flatten for an MLP
    train_images = train_images.view(train_images.shape[0], -1)
    test_images = test_images.view(test_images.shape[0], -1)

    # Optional: normalize if stored as 0..255
    if train_images.max() > 1.0:
        train_images = train_images / 255.0
        test_images = test_images / 255.0

    return TensorDataset(train_images, train_targets), TensorDataset(test_images, test_targets)

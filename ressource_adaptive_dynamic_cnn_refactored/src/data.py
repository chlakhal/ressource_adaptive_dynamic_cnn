# data.py
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Normalization constants for CIFAR-10 dataset
# These are the per-channel mean and standard deviation values
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

def get_loaders(data_dir="./data", batch_size=128, num_workers=2):
    """
    Create PyTorch DataLoaders for CIFAR-10 training and test sets.
    Args:
        data_dir (str): directory to store/download CIFAR-10
        batch_size (int): number of samples per batch
        num_workers (int): number of worker threads for data loading
    Returns:
        train_loader, test_loader: DataLoader objects for training and testing
    """

    # Transformations for training set:
    # - Random crop with padding (data augmentation)
    # - Random horizontal flip (data augmentation)
    # - Convert to tensor
    # - Normalize with CIFAR-10 mean and std
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # Transformations for test set:
    # - Convert to tensor
    # - Normalize with CIFAR-10 mean and std
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # Load CIFAR-10 training and test datasets
    train = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    # Common DataLoader parameters
    # - pin_memory=True: speeds up GPU transfer
    # - shuffle=True for training, False for test
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    # Return DataLoaders for training and testing
    return DataLoader(train, shuffle=True, **common), DataLoader(test, shuffle=False, **common)

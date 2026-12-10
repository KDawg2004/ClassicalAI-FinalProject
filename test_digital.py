"""Evaluate the frozen digital classifier on MNIST digits 0 through 5."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision.datasets import MNIST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path, help='Exported neural network .npy weights')
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent.parent / 'mnist_data')
    args = parser.parse_args()

    weights = np.load(args.weights, allow_pickle=False)
    if weights.shape == (64, 6):
        weights = weights.T
    if weights.shape != (6, 64) or not np.isfinite(weights).all():
        raise ValueError('Expected finite weights with shape (6, 64) or (64, 6).')

    model = torch.nn.Linear(64, 6, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.as_tensor(weights, dtype=torch.float32))
    model.eval()

    dataset = MNIST(root=str(args.data), train=False, download=True)
    images, labels = [], []
    for image, label in dataset:
        if 0 <= label <= 5:
            image = image.resize((8, 8), Image.Resampling.LANCZOS)
            images.append(np.asarray(image, dtype=np.float32).reshape(64) / 255.0)
            labels.append(label)

    inputs = torch.from_numpy(np.stack(images))
    targets = np.asarray(labels, dtype=np.int64)
    with torch.inference_mode():
        predictions = model(inputs).argmax(dim=1).numpy()

    confusion = np.zeros((6, 6), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    correct = int(np.trace(confusion))
    total = len(targets)
    print(f'Weights: {args.weights}')
    print(f'Total test images: {total}')
    print(f'Correct predictions: {correct}')
    print(f'Incorrect predictions: {total - correct}')
    print(f'Overall accuracy: {100 * correct / total:.2f}%')
    print('\nAccuracy by digit:')
    for digit in range(6):
        count = int(confusion[digit].sum())
        hits = int(confusion[digit, digit])
        print(f'{digit}: {hits}/{count} ({100 * hits / count:.2f}%)')
    print('\nConfusion matrix (rows = actual, columns = predicted):')
    print(confusion)
    output = Path(__file__).resolve().parent / 'digital_confusion_matrix.csv'
    np.savetxt(output, confusion, fmt='%d', delimiter=',', header='0,1,2,3,4,5', comments='')
    print(f'Confusion matrix saved to {output}')


if __name__ == '__main__':
    main()

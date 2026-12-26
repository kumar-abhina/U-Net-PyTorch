"""Train U-Net to separate the material from the background, test it and plot the results."""

import argparse
import csv
import pathlib
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MaterialDataset
from unet import UNet


def find_pairs(root, material):
    """Return (photo, mask) paths, matched by file name."""
    folders = sorted(p for p in (root / "image").iterdir() if p.is_dir())
    if material != "all":
        folders = [root / "image" / material]
    pairs = []
    for folder in folders:
        for photo in sorted(folder.glob("*.jpg")):
            mask = root / "mask" / folder.name / photo.name
            if not mask.exists():
                raise FileNotFoundError(f"No mask for {photo}")
            pairs.append((photo, mask))
    if not pairs:
        raise FileNotFoundError(f"No photos found in {root / 'image'}")
    return pairs


def load_data(args):
    """Split the photos into 70% training, 10% validation and 20% test."""
    pairs = find_pairs(args.data, args.material)
    random.Random(args.seed).shuffle(pairs)
    test, valid = round(0.2 * len(pairs)), round(0.1 * len(pairs))
    parts = pairs[test + valid :], pairs[test : test + valid], pairs[:test]
    loaders = []
    for i, part in enumerate(parts):
        dataset = MaterialDataset(*zip(*part), size=args.size, augment=i == 0)
        loaders.append(
            DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=i == 0,
                num_workers=args.workers,
                persistent_workers=args.workers > 0,
            )
        )
    return loaders


def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = criterion(model(images), masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(images)
    return total / len(loader.dataset)


def scores(predicted, masks):
    """Return IoU, Dice and pixel accuracy of every photo in a batch."""
    predicted, masks = predicted.flatten(1).bool(), masks.flatten(1).bool()
    both = (predicted & masks).sum(1).float()
    either = (predicted | masks).sum(1).float()
    iou = both / either.clamp(min=1)
    dice = 2 * both / (predicted.sum(1) + masks.sum(1)).clamp(min=1)
    accuracy = (predicted == masks).float().mean(1)
    return torch.stack([iou, dice, accuracy], dim=1).cpu()


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Return the loss, and the scores of the model and of a mask that is all material."""
    model.eval()
    loss, model_scores, full_scores = 0.0, [], []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss += criterion(outputs, masks).item() * len(images)
        model_scores.append(scores(outputs > 0, masks))
        full_scores.append(scores(torch.ones_like(masks), masks))
    return loss / len(loader.dataset), torch.cat(model_scores), torch.cat(full_scores)


def save_table(dataset, model_scores, full_scores, out):
    """Save and print the mean test scores of every material, and draw the IoU."""
    materials = [path.parent.name for path in dataset.image_paths]
    rows = []
    for name in [*sorted(set(materials)), "all"]:
        chosen = torch.tensor([name in (material, "all") for material in materials])
        rows.append([name, int(chosen.sum())])
        for values in (model_scores[chosen].mean(0), full_scores[chosen].mean(0)):
            rows[-1] += [round(value, 4) for value in values.tolist()]
    names = ["iou", "dice", "accuracy"]
    header = ["material", "photos", *names, *(f"all_marked_{name}" for name in names)]
    with open(out / "test_scores.csv", "w", newline="") as file:
        csv.writer(file).writerows([header, *rows])
    print(*header, sep=", ")
    for row in rows:
        print(*row, sep=", ")

    rows = sorted(rows[:-1], key=lambda row: row[2]) + rows[-1:]
    fig, axis = plt.subplots(figsize=(9, 0.45 * len(rows) + 1.2))
    height = 0.38
    for shift, column, label, color in (
        (0.2, 2, "U-Net", "tab:blue"),
        (-0.2, 5, "Whole photo marked as material", "lightgray"),
    ):
        places = [i + shift for i in range(len(rows))]
        values = [row[column] for row in rows]
        axis.barh(places, values, height, color=color, label=label)
        for place, value in zip(places, values):
            axis.text(value + 0.005, place, f"{value:.2f}", va="center", fontsize=8)
    axis.set_yticks(range(len(rows)), [f"{row[0]} ({row[1]})" for row in rows])
    axis.set(xlim=(0, 1.05), xlabel="Mean IoU of the test photos")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncols=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "test_iou.png", dpi=150)


@torch.no_grad()
def plot_steps(model, dataset, model_scores, device, out):
    """Follow two typical photos through the network."""
    order = model_scores[:, 0].argsort()
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.9))
    for row, share in zip(axes, (0.75, 0.25)):
        index = order[round(share * (len(order) - 1))].item()
        image, mask = dataset[index]
        probability = model(image[None].to(device)).sigmoid()[0, 0].float().cpu()
        photo = image.permute(1, 2, 0)
        marked = (probability > 0.5).float()[..., None]
        overlay = photo * (0.35 + 0.65 * marked) + (1 - marked) * torch.tensor([0.0, 0.1, 0.45])
        row[0].imshow(photo)
        row[1].imshow(probability, cmap="viridis", vmin=0, vmax=1)
        row[2].imshow(marked[..., 0], cmap="gray", vmin=0, vmax=1)
        row[3].imshow(overlay.clamp(0, 1))
        row[4].imshow(mask[0], cmap="gray", vmin=0, vmax=1)
        name = dataset.image_paths[index].parent.name
        row[0].set_ylabel(f"{name}, IoU {model_scores[index, 0]:.2f}", fontsize=11)
    titles = (
        "1. Photo",
        "2. Probability of material",
        "3. Mask above 0.5",
        "4. Overlay",
        "True mask",
    )
    for axis, title in zip(axes[0], titles):
        axis.set_title(title)
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(out / "steps.png", dpi=130)


def plot_training(rows, out):
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in rows], label="Training")
    axes[0].plot(epochs, [row["valid_loss"] for row in rows], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axes[1].plot(epochs, [row["valid_iou"] for row in rows], label="IoU")
    axes[1].plot(epochs, [row["valid_dice"] for row in rows], label="Dice")
    axes[1].set(title="Validation scores", xlabel="Epoch", ylabel="Score")
    for axis in axes:
        axis.grid(alpha=0.4)
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=150)


@torch.no_grad()
def plot_predictions(model, dataset, device, out, seed, count=6):
    """Show random test photos with the true and the predicted mask."""
    model.eval()
    chosen = random.Random(seed).sample(range(len(dataset)), min(count, len(dataset)))
    fig, axes = plt.subplots(3, len(chosen), figsize=(2.2 * len(chosen), 7), squeeze=False)
    for column, index in enumerate(chosen):
        image, mask = dataset[index]
        predicted = (model(image[None].to(device))[0] > 0).float().cpu()
        iou = scores(predicted[None], mask[None])[0, 0].item()
        axes[0, column].imshow(image.permute(1, 2, 0))
        axes[1, column].imshow(mask[0], cmap="gray", vmin=0, vmax=1)
        axes[2, column].imshow(predicted[0], cmap="gray", vmin=0, vmax=1)
        axes[2, column].set_xlabel(f"IoU {iou:.2f}")
    for row, label in enumerate(("Photo", "True mask", "Predicted mask")):
        axes[row, 0].set_ylabel(label)
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(out / "predictions.png", dpi=150)


def main():
    base = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=pathlib.Path, default=base / "FMD_data")
    parser.add_argument("--material", default="all", help="one folder of FMD, or all")
    parser.add_argument("--output-dir", type=pathlib.Path, default=base / "results")
    parser.add_argument("--weights", type=pathlib.Path, default=base / "unet_fmd.pth")
    parser.add_argument("--test-only", action="store_true", help="test saved weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, valid_loader, test_loader = load_data(args)
    sizes = [len(loader.dataset) for loader in (train_loader, valid_loader, test_loader)]
    print("Photos for training, validation and test:", *sizes, flush=True)

    model = UNet().to(device)
    criterion = nn.BCEWithLogitsLoss()

    if not args.test_only:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        # The learning rate falls to zero along a cosine
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
        rows, best = [], -1.0
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
            valid_loss, valid_scores, _ = evaluate(model, valid_loader, criterion, device)
            iou, dice, _ = valid_scores.mean(0).tolist()
            scheduler.step()
            rows.append(
                dict(
                    epoch=epoch,
                    train_loss=round(loss, 4),
                    valid_loss=round(valid_loss, 4),
                    valid_iou=round(iou, 4),
                    valid_dice=round(dice, 4),
                )
            )
            print(", ".join(f"{key} {value}" for key, value in rows[-1].items()), flush=True)
            # Keep the weights of the best epoch, chosen on the validation photos
            if iou > best:
                best = iou
                torch.save(model.state_dict(), args.weights)
        with open(args.output_dir / "training.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        plot_training(rows, args.output_dir)

    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    loss, model_scores, full_scores = evaluate(model, test_loader, criterion, device)
    print(f"Test loss {loss:.4f}")
    save_table(test_loader.dataset, model_scores, full_scores, args.output_dir)
    plot_steps(model, test_loader.dataset, model_scores, device, args.output_dir)
    plot_predictions(model, test_loader.dataset, device, args.output_dir, args.seed)


if __name__ == "__main__":
    main()

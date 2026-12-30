"""Fine-tune an ImageNet ResNet18 to tell ants from bees.

Reports the last epoch rather than the best one: choosing the epoch by
validation accuracy and then quoting that accuracy would overstate the result.
"""
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from common import DATA, MEAN, MODELS, STD, eval_dataset, new_model

EPOCHS = 15


def main() -> None:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    augment = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train = DataLoader(datasets.ImageFolder(DATA / "train", augment), batch_size=4, shuffle=True)
    val = DataLoader(eval_dataset("val"), batch_size=32)

    model = new_model(pretrained=True).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    for epoch in range(EPOCHS):
        model.train()
        # Four images are too few to estimate BatchNorm statistics, so keep the
        # ImageNet ones. The last epochs then agree to within two images.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        total = 0.0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()  # gradients add up across steps unless cleared
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        schedule.step()

        model.eval()
        with torch.no_grad():
            correct = sum((model(x.to(device)).argmax(1).cpu() == y).sum().item() for x, y in val)
        print(f"epoch {epoch + 1:2d}  loss {total / len(train.dataset):.4f}  val {correct}/{len(val.dataset)}")

    MODELS.mkdir(exist_ok=True)
    torch.save(model.cpu().state_dict(), MODELS / "resnet18.pt")


if __name__ == "__main__":
    main()

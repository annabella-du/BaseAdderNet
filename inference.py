import time
import os
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from resnet20 import resnet20


def load_model(device, model_path="models/ResNet20-AdderNet.pth"):
    model = resnet20().to(device)
    model = torch.nn.DataParallel(model)
    if not os.path.isfile(model_path):
        print(f"=> no checkpoint found at '{model_path}'")
        return model, False

    print(f"=> loading checkpoint '{model_path}'")
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    if not any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {('module.' + k): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    print(f"=> loaded checkpoint '{model_path}'")
    return model, True


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count else 0.0


def accuracy(output, target):
    with torch.no_grad():
        pred = output.argmax(dim=1)
        correct = pred.eq(target).sum().item()
        return (correct / target.size(0)) * 100.0


def validate(val_loader, model, device):
    meter = AverageMeter()
    model.eval()
    batch_size = getattr(val_loader, 'batch_size', 512)
    # warm-up to avoid first-batch overheads
    warmup_iters = 5
    with torch.no_grad():
        for _ in range(warmup_iters):
            x = torch.randn(batch_size, 3, 32, 32, device=device)
            _ = model(x)
    with torch.no_grad():
        for i, (input, target) in enumerate(val_loader):
            if device.type == 'cuda':
                input = input.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                # use CUDA events for accurate GPU timing
                torch.cuda.synchronize()
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                output = model(input)
                end_evt.record()
                torch.cuda.synchronize()
                batch_time = start_evt.elapsed_time(end_evt)
            else:
                input = input.to(device)
                target = target.to(device)
                start = time.perf_counter()
                output = model(input)
                batch_time = (time.perf_counter() - start) * 1000.0
            acc1 = accuracy(output, target)
            meter.update(acc1, input.size(0))
            print(f'Batch {i}: Avg Acc@1: {meter.avg:.3f}, Time: {batch_time:.2f}ms')
    return meter.avg


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=> device: {device}")
    model, ok = load_model(device)
    if not ok:
        return

    val_loader = torch.utils.data.DataLoader(
        datasets.CIFAR10(
            "./data_cifar10/",
            train=False,
            download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ]),
        ),
        batch_size=512,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == 'cuda'),
    )

    print("=> validating") 
    acc1 = validate(val_loader, model, device)
    print(f' * Final Acc@1 {acc1:.3f}')


if __name__ == '__main__':
    main()
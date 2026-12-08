import os
import time
import torch
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms
from torch.utils.data import DataLoader 
import argparse
import math
import adder
import csv
from resnet20 import resnet20
from resnet20_cnn import resnet20 as resnet20_cnn

parser = argparse.ArgumentParser(description='train-addernet')

# Basic model parameters.
parser.add_argument('--data', type=str, default='./data_cifar10/')
parser.add_argument('--output_dir', type=str, default='./models/')
parser.add_argument('--model', choices=['adder', 'cnn'], default='adder')
parser.add_argument('--eta', type=float, default=0.1)
parser.add_argument('--epochs', type=int, default=400)
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True) 
name = 'cnn' if args.model == 'cnn' else f'adder_eta{args.eta}'
os.makedirs('results', exist_ok=True)
torch.manual_seed(0)

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

data_train = CIFAR10(args.data,
                   transform=transform_train, 
                   download=True)
data_test = CIFAR10(args.data,
                  train=False,
                  transform=transform_test,
                  download=True)

data_train_loader = DataLoader(data_train, batch_size=128, shuffle=True, num_workers=8)
data_test_loader = DataLoader(data_test, batch_size=100, num_workers=0)

adder.ETA = args.eta
net = (resnet20_cnn() if args.model == 'cnn' else resnet20()).cuda()
criterion = torch.nn.CrossEntropyLoss().cuda()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

def adjust_learning_rate(optimizer, epoch):
    """For resnet, the lr starts from 0.1, and is divided by 10 at 80 and 120 epochs"""
    lr = 0.05 * (1 + math.cos(float(epoch) / args.epochs * math.pi))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
        
def train(epoch):
    adjust_learning_rate(optimizer, epoch)
    epoch_start_time = time.time()
    net.train()
    loss_list = []
    for i, (images, labels) in enumerate(data_train_loader):
        images, labels = images.cuda(), labels.cuda()

        optimizer.zero_grad()
 
        output = net(images)
 
        loss = criterion(output, labels)
 
        loss_list.append(loss.data.item())
 
        loss.backward()
        optimizer.step()
    # End of epoch timing
    epoch_total_time = time.time() - epoch_start_time
    print('Epoch %d total time: %.2f sec' % (epoch, epoch_total_time))
 
 
def test():
    net.eval()
    total_correct = 0
    total_loss  = 0.0
    with torch.no_grad():
        for i, (images, labels) in enumerate(data_test_loader):
            images, labels = images.cuda(), labels.cuda()
            output = net(images)
            total_loss += criterion(output, labels).item() * labels.size(0)
            total_correct += (output.argmax(1) == labels).sum().item()
    avg_loss = total_loss / len(data_test)
    acc = total_correct / len(data_test)
    print('Test Avg. Loss: %f, Accuracy: %f' % (avg_loss, acc))
    return avg_loss, acc
 
 
def main():
    print('Run:', name)
    with open(f'results/{name}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'test_loss', 'test_acc'])
        for e in range(1, args.epochs + 1):
            train_loss = train(e)
            test_loss, acc = test()
            writer.writerow([e, train_loss, test_loss, acc])
            f.flush()
    torch.save(net.state_dict(), os.path.join(args.output_dir, name + '.pth'))
 
 
if __name__ == '__main__':
    main()

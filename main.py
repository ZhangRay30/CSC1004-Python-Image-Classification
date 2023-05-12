from __future__ import print_function
import argparse
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR
import re

from utils.config_utils import read_args, load_config, Dict2Object


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        # x = F.relu(x)
        x = self.conv2(x)
        # x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        # x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


def train(args, model, device, train_loader, optimizer, epoch):
    """
    train the model and return the training accuracy
    :param args: input arguments
    :param model: neural network model
    :param device: the device where model stored
    :param train_loader: data loader
    :param optimizer: optimizer
    :param epoch: current epoch
    :return:
    """
    model.train()
    train_loss = 0
    correct = 0
    total = len(train_loader.dataset)
    with open(f"results_run_mean{i}.txt", "a") as f:
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

            if batch_idx % args.log_interval == 0:
                training_acc = 100. * correct / total
                print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\tAccuracy: {:.2f}'.format(
                    epoch, batch_idx * len(data), len(train_loader.dataset),
                           100. * batch_idx / len(train_loader), loss.item(), training_acc))

            # write to file after calculating accuracy
            training_acc = 100. * correct / len(train_loader.dataset)

        training_loss = train_loss / len(train_loader.dataset)
        f.write('Training Loss: {:.4f}, Training Accuracy: {}/{} ({:.2f})'.format(
            training_loss, correct, len(train_loader.dataset), training_acc))
    return training_acc, training_loss


def test(model, device, test_loader):
    """
    test the model and return the testing accuracy
    :param model: neural network model
    :param device: the device where model stored
    :param test_loader: data loader
    :return:
    """
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    testing_loss = test_loss / len(test_loader.dataset)
    testing_acc = 100. * correct / len(test_loader.dataset)

    # save testing accuracy and loss to file
    with open(f"results_run_mean{i}.txt", "a") as f:
        f.write('Testing Loss: {:.4f}, Testing Accuracy: {}/{} ({:.2f})\n'.format(
            testing_loss, correct, len(test_loader.dataset), testing_acc))
    return testing_acc, testing_loss


def plot(title, xlabel, ylabel, x, y):
    """
    plot the given data
    :param title: plot title
    :param xlabel: x-axis label
    :param ylabel: y-axis label
    :param x: x-axis data
    :param y: y-axis data
    """
    plt.plot(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.show()


def run(config, seed, i):
    use_cuda = not config.no_cuda and torch.cuda.is_available()
    use_mps = not config.no_mps and torch.backends.mps.is_available()

    torch.manual_seed(seed)

    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    train_kwargs = {'batch_size': config.batch_size, 'shuffle': True}
    test_kwargs = {'batch_size': config.test_batch_size, 'shuffle': True}
    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True, }
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

    # download data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset1 = datasets.MNIST('./', train=True, download=True, transform=transform)
    dataset2 = datasets.MNIST('./', train=False, transform=transform)

    """add random seed to the DataLoader, pls modify this function"""
    train_loader = torch.utils.data.DataLoader(dataset1, **train_kwargs)
    test_loader = torch.utils.data.DataLoader(dataset2, **test_kwargs)

    model = Net().to(device)
    optimizer = optim.SGD(model.parameters(), lr=config.lr)

    """record the performance"""
    epoches = []
    training_accuracies = []
    training_loss = []
    testing_accuracies = []
    testing_loss = []

    scheduler = StepLR(optimizer, step_size=1, gamma=config.gamma)

    for epoch in range(1, config.epochs + 1):
        train_acc, train_loss = train(config, model, device, train_loader, optimizer, epoch)
        """record training info"""
        training_accuracies.append(train_acc)
        training_loss.append(train_loss)
        epoches.append(epoch)

        if epoch % config.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, epoch * len(train_loader.dataset), len(train_loader.dataset),
                       100. * epoch / config.epochs, train_loss / len(train_loader)))

        test_acc, test_loss = test(model, device, test_loader)
        """record testing info"""
        testing_accuracies.append(test_acc)
        testing_loss.append(test_loss)

        scheduler.step()

    """plotting training performance with the records"""
    plot("Training Loss vs. Epoch", "Epoch", "Loss", epoches, training_loss)
    plot("Training Accuracy vs. Epoch", "Epoch", "Loss", epoches, testing_accuracies)

    """plotting testing performance with the records"""
    plot("Testing Accuracy vs. Epoch", "Epoch", "Accuracy/Loss", epoches, testing_accuracies)
    plot("Testing Loss vs. Epoch", "Epoch", "Accuracy/Loss", epoches, testing_loss)

    if config.save_model:
        torch.save(model.state_dict(), "mnist_cnn.pt")


def plot_mean():
    """
    Read the recorded results.
    Plot the mean results after three runs.
    :return:
    """
    # Load the results from the three runs
    results = {"Training Loss": [], "Training Accuracy": [], "Testing Loss": [], "Testing Accuracy": []}
    for i in range(1, 4):
        with open(f"results_run_mean{i}.txt", "r+") as f:
            lines = f.readlines()

            for line in lines:
                match_loss = re.search(r'Training Loss: (\d+\.\d+)', line)
                if match_loss:
                    loss = float(match_loss.group(1))
                    results["Training Loss"].append(loss)

                match_acc = re.search(r'Training Accuracy: (\d+)/\d+ \((\d+\.\d+)\)', line)
                if match_acc:
                    accuracy = float(match_acc.group(2))
                    results["Training Accuracy"].append(accuracy)

                match_test_loss = re.search(r'Testing Loss: (\d+\.\d+)', line)
                if match_test_loss:
                    test_loss = float(match_test_loss.group(1))
                    results["Testing Loss"].append(test_loss)

                match_test_acc = re.search(r'Testing Accuracy: (\d+)/\d+ \((\d+\.\d+)\)', line)
                if match_test_acc:
                    test_accuracy = float(match_test_acc.group(2))
                    results["Testing Accuracy"].append(test_accuracy)

    # Calculate the mean values for each epoch
    mean_results = {key: sum(values) / len(values) for key, values in results.items()}

    # Plot the mean results for each metric
    for key, value in mean_results.items():
        x = list(range(1, len(results["Training Loss"]) + 1))
        y = results[key]
        plot(f"Mean {key} over 3 Runs", "Epoch", key, x, y)


if __name__ == '__main__':
    arg = read_args()

    """toad training settings"""
    config = load_config(arg)

    """train model and record results"""
    seeds = [123, 321, 666]
    i = 1
    for seed in seeds:
        run(config, seed, i)
        i += 1

    """plot the mean results"""
    plot_mean()

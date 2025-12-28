import flwr as fl
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Model (same as server)
# ---------------------------
class SimpleCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 1st conv
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),  # 32x16x16

            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1), # 2nd conv
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2)   # 64x8x8
        )

        self.classifier = torch.nn.Linear(64 * 8 * 8, 10)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
# ---------------------------
# Data loader for 5 clients
# ---------------------------
def load_data(cid):
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    split = len(dataset) // 5
    parts = random_split(dataset, [split] * 5)
    train_dataset = parts[cid]  # cid = 0..4
    trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_data = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    testloader = DataLoader(test_data, batch_size=64)
    return trainloader, testloader

# ---------------------------
# Client
# ---------------------------
class CIFARClient(fl.client.NumPyClient):
    def __init__(self, train, test):
        self.model = SimpleCNN().to(DEVICE)
        self.trainloader = train
        self.testloader = test
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=5e-4)

    def get_parameters(self, config=None):
        return [p.cpu().detach().numpy() for p in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        keys = list(self.model.state_dict().keys())
        state_dict = {k: torch.tensor(v) for k, v in zip(keys, parameters)}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        for epoch in range(1):  # local epoch
            for xb, yb in self.trainloader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                self.optimizer.zero_grad()
                loss = F.cross_entropy(self.model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
        return self.get_parameters(), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        loss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in self.testloader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = self.model(xb)
                loss += F.cross_entropy(out, yb).item()
                correct += (out.argmax(1) == yb).sum().item()
        acc = correct / len(self.testloader.dataset)
        print(f"📊 Client Eval Acc: {acc:.4f}")
        return float(loss), len(self.testloader.dataset), {"accuracy": acc}

# ---------------------------
# Start client
# ---------------------------
from flwr.client import start_client

class WrappedClient(fl.client.NumPyClient):
    def __init__(self, client: CIFARClient):
        self.client = client
    def get_parameters(self, config=None):
        return self.client.get_parameters(config)
    def fit(self, parameters, config):
        return self.client.fit(parameters, config)
    def evaluate(self, parameters, config):
        return self.client.evaluate(parameters, config)

if __name__ == "__main__":
    cid = int(input("Enter Client ID (0..4): ").strip())
    train, test = load_data(cid)
    client = WrappedClient(CIFARClient(train, test))
    start_client(server_address="localhost:8082", client=client)

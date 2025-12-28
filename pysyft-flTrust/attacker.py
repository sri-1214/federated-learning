#!/usr/bin/env python3
"""
fltrust_sim_with_attacker.py

Same as minimal logging version, but asks at runtime which client should be the attacker.
Default FLIP_RATE is 0.3 (30% of labels flipped by attacker).

Usage:
    python fltrust_sim_with_attacker.py
Then follow the prompt to enter an attacker id (0..NUM_CLIENTS-1) or press Enter for no attacker.
"""

import random
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split, Subset
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# -----------------------
# Config (Attacker Enabled by prompt)
# -----------------------
NUM_CLIENTS = 5
# ATTACKER_ID will be read from input at runtime
FLIP_RATE = 0.3          # <- default changed to 0.3
NUM_ROUNDS = 20
LOCAL_EPOCHS = 1
BATCH_SIZE = 32
SERVER_BATCH = 64
LR_CLIENT = 5e-4
LR_SERVER = 1e-2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# -----------------------
# Prompt user for attacker id
# -----------------------
def ask_attacker_id():
    prompt = (
        f"Enter attacker client id (0 .. {NUM_CLIENTS-1}),\n"
        "or press Enter / type 'none' to run with NO attacker: "
    )
    val = input(prompt).strip().lower()
    if val == "" or val == "none" or val == "no":
        return None
    try:
        cid = int(val)
        if 0 <= cid < NUM_CLIENTS:
            return cid
        else:
            print(f"Invalid id: {cid}. Must be 0..{NUM_CLIENTS-1}. Running with NO attacker.")
            return None
    except ValueError:
        print(f"Invalid input '{val}'. Running with NO attacker.")
        return None

ATTACKER_ID = ask_attacker_id()
if ATTACKER_ID is None:
    print("→ Running with NO attacker (all clients honest).")
else:
    print(f"→ Attacker set to client {ATTACKER_ID} with FLIP_RATE={FLIP_RATE}")

# -----------------------
# Simple CNN model
# -----------------------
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

# -----------------------
# Helper functions
# -----------------------
def state_dict_to_numpy_list(state_dict):
    return [v.detach().cpu().numpy() for v in state_dict.values()]

def numpy_list_to_state_dict(numpy_list, reference_state_dict):
    keys = list(reference_state_dict.keys())
    new_state = {}
    idx = 0
    for k in keys:
        arr = numpy_list[idx]
        new_state[k] = torch.tensor(arr)
        idx += 1
    return new_state

def flatten_list(numpy_list):
    return np.concatenate([p.flatten() for p in numpy_list])

def unflatten_to_list(flat_vec, template_list):
    new = []
    idx = 0
    for p in template_list:
        size = p.size
        new.append(flat_vec[idx:idx+size].reshape(p.shape))
        idx += size
    return new

# -----------------------
# Dataset
# -----------------------
transform = transforms.Compose([transforms.ToTensor()])
train_full = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test_full = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

targets_arr = np.array(train_full.targets)
indices = []
for cls in range(10):
    cls_idx = np.where(targets_arr == cls)[0]
    np.random.shuffle(cls_idx)
    indices.extend(cls_idx[:500])
server_subset = Subset(train_full, indices)
server_loader = DataLoader(server_subset, batch_size=SERVER_BATCH, shuffle=True)

remaining_indices = list(set(range(len(train_full))) - set(indices))
remaining_dataset = Subset(train_full, remaining_indices)
split_size = len(remaining_dataset) // NUM_CLIENTS
splits = [split_size] * NUM_CLIENTS
splits[-1] = len(remaining_dataset) - sum(splits[:-1])
client_datasets = random_split(remaining_dataset, splits)
client_loaders = [DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True) for ds in client_datasets]
test_loader = DataLoader(test_full, batch_size=SERVER_BATCH)

# -----------------------
# Train / Eval helpers
# -----------------------
def client_train_one_epoch(model, dataloader, optimizer, attacker=False, flip_rate=0.0):
    model.train()
    for xb, yb in dataloader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        if attacker and flip_rate > 0:
            mask = (torch.rand(len(yb), device=yb.device) < flip_rate)
            if mask.any():
                yb = yb.clone()
                yb[mask] = (yb[mask] + 1) % 10
        optimizer.zero_grad()
        out = model(xb)
        loss = F.cross_entropy(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

def evaluate_loss_acc(model, loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            total_loss += F.cross_entropy(out, yb, reduction="sum").item()
            preds = out.argmax(1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    avg_loss = total_loss / (total + 1e-12)
    acc = correct / (total + 1e-12)
    return avg_loss, acc

def evaluate_full_metrics(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            p = out.argmax(1)
            preds.extend(p.cpu().numpy())
            labels.extend(yb.cpu().numpy())
    preds = np.array(preds); labels = np.array(labels)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="macro")
    cm = confusion_matrix(labels, preds)
    return acc, prec, rec, f1, cm

# -----------------------
# Model setup
# -----------------------
global_model = SimpleCNN().to(DEVICE)
client_models = [SimpleCNN().to(DEVICE) for _ in range(NUM_CLIENTS)]
init_params = state_dict_to_numpy_list(global_model.state_dict())
for cm in client_models:
    cm.load_state_dict(numpy_list_to_state_dict(init_params, cm.state_dict()))

# -----------------------
# Federated Learning (Attacker version)
# -----------------------
for rnd in range(1, NUM_ROUNDS + 1):
    base_params = state_dict_to_numpy_list(global_model.state_dict())
    base_vec = flatten_list(base_params)

    opt_s = torch.optim.SGD(global_model.parameters(), lr=LR_SERVER, momentum=0.9)
    global_model.train()
    for xb, yb in server_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt_s.zero_grad()
        out = global_model(xb)
        loss = F.cross_entropy(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(global_model.parameters(), max_norm=1.0)
        opt_s.step()

    post_params = state_dict_to_numpy_list(global_model.state_dict())
    post_vec = flatten_list(post_params)
    trusted_grad = post_vec - base_vec
    trusted_norm = np.linalg.norm(trusted_grad) + 1e-12

    global_params_numpy = state_dict_to_numpy_list(global_model.state_dict())
    updates, trusts = [], []
    for cid in range(NUM_CLIENTS):
        cm = client_models[cid]
        cm.load_state_dict(numpy_list_to_state_dict(global_params_numpy, cm.state_dict()))
        opt = torch.optim.Adam(cm.parameters(), lr=LR_CLIENT)
        is_att = (ATTACKER_ID is not None and cid == ATTACKER_ID)
        for _ in range(LOCAL_EPOCHS):
            client_train_one_epoch(cm, client_loaders[cid], opt, attacker=is_att, flip_rate=(FLIP_RATE if is_att else 0.0))
        client_params = state_dict_to_numpy_list(cm.state_dict())
        client_vec = flatten_list(client_params)
        client_grad = client_vec - base_vec
        cnorm = np.linalg.norm(client_grad) + 1e-12
        cos_sim = float(np.dot(client_grad, trusted_grad) / (cnorm * trusted_norm))
        trust = max(cos_sim, 0.0)
        trusts.append(trust)
        updates.append(client_grad * (trusted_norm / cnorm))

    trusts = np.array(trusts)
    weights = trusts / (trusts.sum() + 1e-12)
    final = np.zeros_like(base_vec)
    for w, g in zip(weights, updates):
        final += w * g
    new_vec = base_vec + final
    new_params = unflatten_to_list(new_vec, base_params)
    new_state = numpy_list_to_state_dict(new_params, global_model.state_dict())
    global_model.load_state_dict(new_state)

    loss, acc = evaluate_loss_acc(global_model, test_loader)
    print(f"Round {rnd}: Test Loss={loss:.4f}, Test Acc={acc:.4f}")

# -----------------------
# Final Metrics
# -----------------------
print("\n=== FINAL TEST EVALUATION (WITH ATTACKER) ===")
acc, prec, rec, f1, cm = evaluate_full_metrics(global_model, test_loader)
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
print("Confusion Matrix:")
print(cm)

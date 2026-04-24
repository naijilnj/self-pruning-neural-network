import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json


class PrunableLinear(nn.Module):
    
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / np.sqrt(in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))
        
    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


class PrunableNetwork(nn.Module):
    
    def __init__(self):
        super(PrunableNetwork, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x
    
    def get_prunable_layers(self):
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]
    
    def calculate_sparsity_loss(self):
        sparsity_loss = 0.0
        for layer in self.get_prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            sparsity_loss = sparsity_loss + torch.sum(torch.abs(gates))
        return sparsity_loss
    
    def get_sparsity_level(self, threshold=1e-2):
        total_gates = 0
        pruned_gates = 0
        
        for layer in self.get_prunable_layers():
            gates = torch.sigmoid(layer.gate_scores).detach()
            total_gates += gates.numel()
            pruned_gates += (gates < threshold).sum().item()
        
        return (pruned_gates / total_gates) * 100 if total_gates > 0 else 0.0
    
    def get_all_gate_values(self):
        all_gates = []
        for layer in self.get_prunable_layers():
            gates = torch.sigmoid(layer.gate_scores).detach().cpu().numpy()
            all_gates.extend(gates.flatten())
        return np.array(all_gates)


def train_epoch(model, train_loader, optimizer, lambda_param, criterion, device):
    model.train()
    total_loss = 0.0
    
    for images, labels in tqdm(train_loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        
        outputs = model(images)
        classification_loss = criterion(outputs, labels)
        sparsity_loss = model.calculate_sparsity_loss()
        
        total_loss_value = classification_loss + lambda_param * sparsity_loss
        
        optimizer.zero_grad()
        total_loss_value.backward()
        optimizer.step()
        
        total_loss += total_loss_value.item()
    
    return total_loss / len(train_loader)


def evaluate(model, test_loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = (correct / total) * 100
    avg_loss = total_loss / len(test_loader)
    
    return accuracy, avg_loss


def run_experiment(lambda_param, num_epochs=20, batch_size=128, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Lambda: {lambda_param}")
    print("=" * 60)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    train_dataset = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    model = PrunableNetwork().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    best_accuracy = 0.0
    patience = 5
    patience_counter = 0
    training_history = []
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, lambda_param, criterion, device)
        test_accuracy, test_loss = evaluate(model, test_loader, criterion, device)
        sparsity = model.get_sparsity_level()
        
        history_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'sparsity': sparsity
        }
        training_history.append(history_entry)
        
        print(f"Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Test Acc: {test_accuracy:.2f}% | "
              f"Sparsity: {sparsity:.2f}%")
        
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
    
    gate_values = model.get_all_gate_values()
    sparsity_level = model.get_sparsity_level()
    
    results = {
        'lambda': lambda_param,
        'final_test_accuracy': test_accuracy,
        'sparsity_level': sparsity_level,
        'model': model,
        'gate_values': gate_values,
        'training_history': training_history
    }
    
    return results


def main():
    print("=" * 60)
    print("Self-Pruning Neural Network on CIFAR-10")
    print("=" * 60)
    
    lambda_values = [0.0, 0.001, 0.01]
    all_results = {}
    
    for lambda_param in lambda_values:
        results = run_experiment(
            lambda_param=lambda_param,
            num_epochs=20,
            batch_size=128,
            lr=0.001
        )
        all_results[lambda_param] = results
    
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Lambda':<10} {'Test Accuracy':<18} {'Sparsity Level (%)':<20}")
    print("-" * 60)
    for lambda_param in lambda_values:
        results = all_results[lambda_param]
        print(f"{lambda_param:<10} {results['final_test_accuracy']:<18.2f} {results['sparsity_level']:<20.2f}")
    
    json_results = {
        str(lam): {
            'final_test_accuracy': float(results['final_test_accuracy']),
            'sparsity_level': float(results['sparsity_level']),
            'training_history': results['training_history']
        }
        for lam, results in all_results.items()
    }
    
    with open('results.json', 'w') as f:
        json.dump(json_results, f, indent=2)
    print("\nResults saved to results.json")
    
    print("\nGenerating visualizations...")
    
    fig, axes = plt.subplots(1, len(lambda_values), figsize=(15, 4))
    if len(lambda_values) == 1:
        axes = [axes]
    
    for idx, lambda_param in enumerate(lambda_values):
        gates = all_results[lambda_param]['gate_values']
        axes[idx].hist(gates, bins=100, edgecolor='black', alpha=0.7, color='steelblue')
        axes[idx].set_xlabel('Gate Value')
        axes[idx].set_ylabel('Frequency')
        axes[idx].set_title(f'Gate Distribution (λ={lambda_param})')
        axes[idx].axvline(x=0.01, color='r', linestyle='--', label='Pruning Threshold')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('gate_distributions.png', dpi=150, bbox_inches='tight')
    print("Saved: gate_distributions.png")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    accuracies = [all_results[lam]['final_test_accuracy'] for lam in lambda_values]
    sparsities = [all_results[lam]['sparsity_level'] for lam in lambda_values]
    
    for i, (acc, spars, lam) in enumerate(zip(accuracies, sparsities, lambda_values)):
        ax.scatter(spars, acc, s=200, label=f'λ={lam}', alpha=0.7)
        ax.annotate(f'λ={lam}\n({spars:.1f}%, {acc:.1f}%)',
                   xy=(spars, acc), xytext=(10, 10),
                   textcoords='offset points', fontsize=10,
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.3))
    
    ax.set_xlabel('Sparsity Level (%)', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Sparsity vs. Accuracy Trade-off', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('sparsity_accuracy_tradeoff.png', dpi=150, bbox_inches='tight')
    print("Saved: sparsity_accuracy_tradeoff.png")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for lambda_param in lambda_values:
        history = all_results[lambda_param]['training_history']
        epochs = [h['epoch'] for h in history]
        accuracies = [h['test_accuracy'] for h in history]
        sparsities = [h['sparsity'] for h in history]
        
        axes[0].plot(epochs, accuracies, marker='o', label=f'λ={lambda_param}')
        axes[1].plot(epochs, sparsities, marker='s', label=f'λ={lambda_param}')
    
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Test Accuracy (%)', fontsize=11)
    axes[0].set_title('Accuracy over Training', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Sparsity Level (%)', fontsize=11)
    axes[1].set_title('Sparsity over Training', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    print("Saved: training_curves.png")
    
    print("\n" + "=" * 60)
    print("Experiment complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

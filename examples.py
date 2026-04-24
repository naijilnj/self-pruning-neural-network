import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np


class SimplePrunableLinear(nn.Module):
    
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))
    
    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


def example_1_basic_mechanism():
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Gating Mechanism")
    print("="*60)
    
    layer = SimplePrunableLinear(3, 2)
    x = torch.randn(4, 3)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Weight shape: {layer.weight.shape}")
    print(f"Gate scores shape: {layer.gate_scores.shape}")
    
    print("\nInitial gate scores:")
    print(layer.gate_scores.data)
    
    gates = torch.sigmoid(layer.gate_scores)
    print("\nInitial gates (after sigmoid):")
    print(gates)
    
    output = layer(x)
    print(f"\nOutput shape: {output.shape}")
    print("Output values:")
    print(output)
    
    pruned_weights = layer.weight * gates
    print("\nPruned weights (weight * gates):")
    print(pruned_weights)


def example_2_sparsity_loss():
    print("\n" + "="*60)
    print("EXAMPLE 2: Why L1 on Sigmoid Gates Creates Sparsity")
    print("="*60)
    
    gate_scores = torch.randn(100, requires_grad=True)
    
    gates = torch.sigmoid(gate_scores)
    l1_penalty = torch.sum(torch.abs(gates))
    l2_penalty = torch.sum(gates ** 2)
    
    print(f"\nNumber of gates: {gates.numel()}")
    print(f"Mean gate value: {gates.mean():.4f}")
    print(f"L1 penalty (sum of |gates|): {l1_penalty.item():.4f}")
    print(f"L2 penalty (sum of gates²): {l2_penalty.item():.4f}")
    
    gate_vals = np.linspace(0, 1, 100)
    l1_penalties = np.abs(gate_vals)
    l2_penalties = gate_vals ** 2
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(gate_vals, l1_penalties, 'b-', linewidth=2, label='L1: |g|')
    axes[0].plot(gate_vals, l2_penalties, 'r-', linewidth=2, label='L2: g²')
    axes[0].axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
    axes[0].set_xlabel('Gate Value (g)')
    axes[0].set_ylabel('Penalty')
    axes[0].set_title('Loss Function Shape')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    l1_grad = np.ones_like(gate_vals)
    l2_grad = 2 * gate_vals
    
    axes[1].plot(gate_vals, l1_grad, 'b-', linewidth=2, label='L1 gradient')
    axes[1].plot(gate_vals, l2_grad, 'r-', linewidth=2, label='L2 gradient')
    axes[1].axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Equilibrium')
    axes[1].set_xlabel('Gate Value (g)')
    axes[1].set_ylabel('Gradient Magnitude')
    axes[1].set_title('Incentive to Prune (Gradient)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('example_l1_vs_l2.png', dpi=150)
    print("\nPlot saved: example_l1_vs_l2.png")
    
    print("\nKey Insight:")
    print("- L1 gradient is CONSTANT (=1) everywhere, pushing all values towards 0")
    print("- L2 gradient is WEAK at small g, so values get 'stuck' away from 0")
    print("- L1 creates SHARP discontinuity at g=0, encouraging exact zeros")
    print("- Result: L1 produces BIMODAL distribution (clumps at 0 and 1)")


def example_3_training_dynamics():
    print("\n" + "="*60)
    print("EXAMPLE 3: Gate Evolution During Training")
    print("="*60)
    
    layer = SimplePrunableLinear(10, 5)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.1)
    
    x = torch.randn(32, 10)
    y_target = torch.randn(32, 5)
    
    gate_history = []
    loss_history = []
    sparsity_history = []
    
    lambda_param = 0.01
    
    print("\nTraining for 50 iterations with L1 sparsity penalty...")
    print(f"Lambda (sparsity weight): {lambda_param}")
    
    for iteration in range(50):
        optimizer.zero_grad()
        
        output = layer(x)
        
        mse_loss = F.mse_loss(output, y_target)
        gates = torch.sigmoid(layer.gate_scores)
        sparsity_loss = torch.sum(torch.abs(gates))
        
        total_loss = mse_loss + lambda_param * sparsity_loss
        
        total_loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            gates_detached = torch.sigmoid(layer.gate_scores)
            gate_history.append(gates_detached.cpu().numpy())
            loss_history.append(total_loss.item())
            
            sparsity = (gates_detached < 0.01).sum().item() / gates_detached.numel() * 100
            sparsity_history.append(sparsity)
        
        if (iteration + 1) % 10 == 0:
            print(f"Iteration {iteration+1:3d} | Loss: {total_loss.item():7.4f} | "
                  f"Sparsity: {sparsity:6.2f}% | "
                  f"Mean gate: {gates_detached.mean().item():.4f}")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(loss_history, 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Loss Convergence')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(sparsity_history, 'g-', linewidth=2)
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Sparsity Level (%)')
    axes[0, 1].set_title('Sparsity Growing Over Training')
    axes[0, 1].grid(True, alpha=0.3)
    
    for idx, iteration in enumerate([0, 15, 30, 49]):
        gates_at_iter = gate_history[iteration].flatten()
        axes[1, 0].hist(gates_at_iter, bins=20, alpha=0.5, label=f'Iter {iteration+1}')
    axes[1, 0].set_xlabel('Gate Value')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Gate Distribution Evolution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    final_gates = gate_history[-1].flatten()
    axes[1, 1].hist(final_gates, bins=50, edgecolor='black', color='steelblue', alpha=0.7)
    axes[1, 1].axvline(x=0.01, color='r', linestyle='--', linewidth=2, label='Pruning threshold')
    axes[1, 1].set_xlabel('Gate Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Final Gate Distribution\n(Bimodal = Successful Pruning)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('example_training_dynamics.png', dpi=150)
    print("\nPlot saved: example_training_dynamics.png")
    
    print("\n" + "-"*60)
    print("Training Summary:")
    print(f"Initial sparsity: {sparsity_history[0]:.2f}%")
    print(f"Final sparsity: {sparsity_history[-1]:.2f}%")
    print(f"Initial loss: {loss_history[0]:.4f}")
    print(f"Final loss: {loss_history[-1]:.4f}")


def example_4_lambda_tradeoff():
    print("\n" + "="*60)
    print("EXAMPLE 4: Lambda Trade-off (Sparsity vs. Accuracy)")
    print("="*60)
    
    lambda_values = [0.0, 0.001, 0.01, 0.1]
    results = {}
    
    for lambda_param in lambda_values:
        print(f"\nTraining with λ = {lambda_param}...")
        
        layer = SimplePrunableLinear(20, 10)
        optimizer = torch.optim.Adam(layer.parameters(), lr=0.1)
        
        x = torch.randn(32, 20)
        y_target = torch.randn(32, 10)
        
        best_loss = float('inf')
        final_sparsity = 0
        
        for _ in range(100):
            optimizer.zero_grad()
            output = layer(x)
            
            mse_loss = F.mse_loss(output, y_target)
            gates = torch.sigmoid(layer.gate_scores)
            sparsity_loss = torch.sum(torch.abs(gates))
            
            total_loss = mse_loss + lambda_param * sparsity_loss
            total_loss.backward()
            optimizer.step()
            
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
        
        with torch.no_grad():
            final_output = layer(x)
            final_mse = F.mse_loss(final_output, y_target).item()
            final_gates = torch.sigmoid(layer.gate_scores)
            final_sparsity = (final_gates < 0.01).sum().item() / final_gates.numel() * 100
        
        results[lambda_param] = {
            'mse': final_mse,
            'sparsity': final_sparsity,
            'gates': final_gates.detach().cpu().numpy()
        }
        
        print(f"  MSE Loss: {final_mse:.6f}, Sparsity: {final_sparsity:.2f}%")
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    sparsities = [results[lam]['sparsity'] for lam in lambda_values]
    mses = [results[lam]['mse'] for lam in lambda_values]
    
    axes[0].scatter(sparsities, mses, s=200, alpha=0.7, edgecolors='black', linewidth=2)
    for i, lam in enumerate(lambda_values):
        axes[0].annotate(f'λ={lam}', 
                        xy=(sparsities[i], mses[i]),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=10,
                        bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.3))
    
    axes[0].set_xlabel('Sparsity (%)', fontsize=12)
    axes[0].set_ylabel('MSE Loss', fontsize=12)
    axes[0].set_title('Sparsity vs. Accuracy Trade-off', fontsize=13)
    axes[0].grid(True, alpha=0.3)
    
    for idx, lam in enumerate(lambda_values):
        gates = results[lam]['gates'].flatten()
        axes[1].hist(gates, bins=30, alpha=0.6, label=f'λ={lam}', edgecolor='black')
    
    axes[1].set_xlabel('Gate Value', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Gate Distributions for Different λ', fontsize=13)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('example_lambda_tradeoff.png', dpi=150)
    print("\nPlot saved: example_lambda_tradeoff.png")
    
    print("\n" + "-"*60)
    print(f"{'Lambda':>10} {'MSE Loss':>15} {'Sparsity (%)':>15}")
    print("-"*60)
    for lam in lambda_values:
        print(f"{lam:>10} {results[lam]['mse']:>15.6f} {results[lam]['sparsity']:>15.2f}")


if __name__ == "__main__":
    print("\n")
    print("╔" + "═"*58 + "╗")
    print("║" + "Self-Pruning Network: Minimal Examples".center(58) + "║")
    print("╚" + "═"*58 + "╝")
    
    # Run all examples
    example_1_basic_mechanism()
    example_2_sparsity_loss()
    example_3_training_dynamics()
    example_4_lambda_tradeoff()
    
    print("\n" + "="*60)
    print("All examples completed!")
    print("Generated plots:")
    print("  - example_l1_vs_l2.png")
    print("  - example_training_dynamics.png")
    print("  - example_lambda_tradeoff.png")
    print("="*60)
    print("\nNext: Run 'python pruning_network.py' for CIFAR-10 experiment")
    print()

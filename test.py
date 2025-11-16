import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim

class LargeSimpleNet(nn.Module):
    """
    A simple but computationally intensive network.
    It consists of several large linear layers. The goal is to maximize
    GPU computation (matrix multiplications) with minimal CPU overhead.
    """
    def __init__(self, hidden_dim=4096, num_layers=96):
        super(LargeSimpleNet, self).__init__()
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

def run_simulation(args):
    """
    The main simulation function using DataParallel.
    """
    # Use CUDA if available, otherwise, the script will exit in main.
    device = torch.device(f"cuda:{args.gpu}")

    print(f"Starting training on GPU{args.gpu}...")
    print(f"Parameters: Batch Size={args.batch_size}, Model Dim={args.model_dim}, Steps={args.steps}")

    # 1. Create the model.
    model = LargeSimpleNet(hidden_dim=args.model_dim, num_layers=args.num_layers)

    # 3. Move the model to the primary GPU. DataParallel handles the rest.
    model.to(device)

    # 4. Define a loss function and optimizer.
    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001)

    # 5. Start the main training loop.
    for _ in range(args.steps):
        # --- High GPU, Low CPU Section ---
        # To minimize CPU usage, we generate random data directly on the primary GPU.
        inputs = torch.randn(args.batch_size, args.model_dim, device=device)
        labels = torch.randn(args.batch_size, args.model_dim, device=device)

        # Forward pass
        outputs = model(inputs)

        # Compute loss. The outputs are gathered on the primary device.
        loss = loss_fn(outputs, labels)

        # Backward pass and optimization
        optimizer.zero_grad()
        # Loss is a scalar on the primary device, so .backward() works directly.
        loss.backward()
        optimizer.step()


def main():
    parser = argparse.ArgumentParser(description="PyTorch GPU Mock Training Script")
    parser.add_argument('gpu', type=int)
    parser.add_argument('--batch-size', type=int, default=256,
                        help='input batch size for training (default: 256)')
    parser.add_argument('--model-dim', type=int, default=4096,
                        help='hidden dimension size of the model layers (default: 4096)')
    parser.add_argument('--num-layers', type=int, default=96,
                        help='number of linear layers in the model (default: 96)')
    parser.add_argument('--steps', type=int, default=100000000,
                        help='number of training steps to run (default: 100000000)')
    args = parser.parse_args()
    run_simulation(args)

if __name__ == "__main__":
    main()


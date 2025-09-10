import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class HandCalcNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1, 2)  # 1 neuron input layer → 2 neuron hidden layer
        self.fc2 = nn.Linear(2, 1, bias=False)  # 2 neuron hidden layer → 1 neuron output layer (no bias applied)
        
        # Set known weights for hand calculations
        with torch.no_grad():
            self.fc1.weight = nn.Parameter(torch.tensor([[0.5], [0.3]]))
            self.fc1.bias = nn.Parameter(torch.tensor([0.1, -0.2]))
            self.fc2.weight = nn.Parameter(torch.tensor([[0.4, 0.6]]))
    
    def forward(self, x):
        x = F.relu(self.fc1(x))  
        x = F.relu(self.fc2(x))
        return x

# Create model (no device needed for a small example)
model = HandCalcNetwork()

# Simple data
input_val = torch.tensor([[2.0]])  # Single input
target = torch.tensor([[1.0]])     # Single target

# Define the Cost Function and Optimizer
cost_function = nn.MSELoss() # Mean Sqaured Error
optimizer = optim.SGD(model.parameters(), lr=0.1) # SGD = Stochastic Gradient Descent

print("=== BEFORE TRAINING ===")
print(f"Input: {input_val.item()}")
print(f"Target: {target.item()}")

# Show starting weights
print("\nStarting weights:")
print("fc1.weight:", model.fc1.weight)
print("fc1.bias:", model.fc1.bias)
print("fc2.weight:", model.fc2.weight)

# Forward Pass
output = model(input_val)
loss = cost_function(output, target)

print(f"Prediction: {output.item():.4f}")
print(f"Loss: {loss.item():.4f}")   

print("\n=== GRADIENTS ===")
# Backward pass
optimizer.zero_grad()
loss.backward()

# Show gradients
print("fc1.weight.grad:", model.fc1.weight.grad)
print("fc1.bias.grad:", model.fc1.bias.grad)
print("fc2.weight.grad:", model.fc2.weight.grad)

# Update run optimizer to update gradients
optimizer.step()

print("\n=== AFTER ONE STEP ===")
output_after = model(input_val)
loss_after = cost_function(output_after, target)

print(f"New prediction: {output_after.item():.4f}")
print(f"New loss: {loss_after.item():.4f}")

# Show updated weights
print("\nUpdated weights:")
print("fc1.weight:", model.fc1.weight)
print("fc1.bias:", model.fc1.bias)
print("fc2.weight:", model.fc2.weight)
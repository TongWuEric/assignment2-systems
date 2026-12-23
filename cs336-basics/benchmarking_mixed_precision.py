import torch
import torch.nn as nn
class ToyModel(nn.Module):
 def __init__(self, in_features: int, out_features: int):
  super().__init__()
  self.fc1 = nn.Linear(in_features, 10, bias=False)
  self.ln = nn.LayerNorm(10)
  self.fc2 = nn.Linear(10, out_features, bias=False)
  self.relu = nn.ReLU()
 def forward(self, x):
  x = self.relu(self.fc1(x))
  print("fc1 type: ", x.dtype)
  x = self.ln(x)
  print("ln type: ", x.dtype)
  x = self.fc2(x)
  print("fc2 type: ", x.dtype)
  return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x= torch.randn(128, 10)
x_gt = torch.randn(128, 10)
x = x.to(device)
x_gt = x_gt.to(device)
model = ToyModel(10,10)
model = model.to(device)
with torch.autocast(device_type="cuda", dtype=torch.float16):
  y = model(x)
  print(x.device)
  print(model.fc1.weight.device)
  print("y type: ", y.dtype)
  print("x type: ", x.dtype)
  print("x_gt type: ", x_gt.dtype)
  for name, param in model.named_parameters():
    print(f"Name: {name:<30} | Size: {str(param.size()):<25} | Type: {param.dtype}")
  loss = x_gt - y
  print("loss type: ", loss.dtype)
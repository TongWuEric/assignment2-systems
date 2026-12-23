import torch
s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float32)
print(s)
s = torch.tensor(0,dtype=torch.float16)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float16)
print(s)
s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    # The accumulator is high precision.
    # Only the input value is approximated.
    #it automatically promotes the FP16 tensor to FP32 before performing the addition.
    #So the accumulation itself is accurate.The only error comes from the input quantization.
    #after automatically conversion, the s input becomes more accurate than float16 so the result is more accurate
    s += torch.tensor(0.01,dtype=torch.float16)
print(s)
s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    #This explicitly performs conversion into float32
    x = torch.tensor(0.01,dtype=torch.float16)
    s += x.type(torch.float32)
print(s)
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1)

word = "the "
T = len(word)     # number of characters
size = 8          # numbers used to describe each character

# Random starting numbers for each character
x = torch.randn(T, size)

# Layers that make query, key and value
query = nn.Linear(size, size, bias=False)
key = nn.Linear(size, size, bias=False)
value = nn.Linear(size, size, bias=False)

q = query(x)
k = key(x)
v = value(x)

# 1. Compare every query with every key
scores = q @ k.T / size ** 0.5

# 2. Hide future characters (no cheating)
mask = torch.tril(torch.ones(T, T))
scores = scores.masked_fill(mask == 0, float("-inf"))

# 3. Turn scores into shares that add up to 1
weights = F.softmax(scores, dim=1)

# 4. Mix the values using those shares
output = weights @ v

print("Attention weights:")
for ch, row in zip(word, weights.tolist()):
    print(repr(ch), [round(n, 2) for n in row])

print("Output shape:", output.shape)
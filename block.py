import torch
import torch.nn as nn
import torch.nn.functional as F

# One attention head (your Lesson 4 code)
class Head(nn.Module):
    def __init__(self, size, head_size):
        super().__init__()
        self.query = nn.Linear(size, head_size, bias=False)
        self.key = nn.Linear(size, head_size, bias=False)
        self.value = nn.Linear(size, head_size, bias=False)

    def forward(self, x):
        T = x.shape[1]
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
        mask = torch.tril(torch.ones(T, T))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return weights @ v

# Several heads side by side
class MultiHead(nn.Module):
    def __init__(self, size, num_heads):
        super().__init__()
        head_size = size // num_heads
        self.heads = nn.ModuleList(
            [Head(size, head_size) for _ in range(num_heads)]
        )
        self.combine = nn.Linear(size, size)

    def forward(self, x):
        joined = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.combine(joined)

# A small network applied to each character
class FeedForward(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(size, 4 * size),
            nn.ReLU(),
            nn.Linear(4 * size, size),
        )

    def forward(self, x):
        return self.net(x)

# The full Transformer block
class Block(nn.Module):
    def __init__(self, size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(size)
        self.attention = MultiHead(size, num_heads)
        self.norm2 = nn.LayerNorm(size)
        self.feed_forward = FeedForward(size)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x

# Test (runs only when you run this file directly)
if __name__ == "__main__":
    x = torch.randn(1, 8, 32)   # 1 text, 8 characters, 32 numbers each
    block = Block(size=32, num_heads=4)
    print("Input shape: ", x.shape)
    print("Output shape:", block(x).shape)
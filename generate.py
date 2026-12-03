import torch
import torch.nn as nn
import torch.nn.functional as F
from block import Block

# These must match train.py
block_size = 128
size = 128
num_heads = 4
num_layers = 4

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
char_to_num = {ch: i for i, ch in enumerate(chars)}
num_to_char = {i: ch for i, ch in enumerate(chars)}

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_table = nn.Embedding(len(chars), size)
        self.position_table = nn.Embedding(block_size, size)
        self.blocks = nn.Sequential(
            *[Block(size, num_heads) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(size)
        self.output = nn.Linear(size, len(chars))

    def forward(self, x):
        positions = torch.arange(x.shape[1])
        h = self.token_table(x) + self.position_table(positions)
        h = self.blocks(h)
        h = self.final_norm(h)
        return self.output(h)

# Load what the model learned
model = GPT()
model.load_state_dict(torch.load("bigger_gpt.pt"))
model.eval()

prompt = "ROMEO:"

for temperature in [0.3, 0.8, 1.2]:
    torch.manual_seed(1)   # same luck for a fair comparison
    context = torch.tensor([[char_to_num[ch] for ch in prompt]])

    with torch.no_grad():
        for _ in range(200):
            scores = model(context[:, -block_size:])
            chances = F.softmax(scores[:, -1, :] / temperature, dim=-1)
            next_num = torch.multinomial(chances, 1)
            context = torch.cat([context, next_num], dim=1)

    print("\n========== TEMPERATURE", temperature, "==========")
    print("".join(num_to_char[n] for n in context[0].tolist()))
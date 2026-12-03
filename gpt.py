import torch
import torch.nn as nn
import torch.nn.functional as F
from block import Block   # your Lesson 5 file

torch.manual_seed(1)

# Settings
block_size = 32    # characters the model can see
batch_size = 16    # pieces of text studied at once
size = 64          # numbers describing each character
num_heads = 4
num_layers = 2     # Transformer blocks stacked
steps = 1000

# 1. Text and tokeniser
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
char_to_num = {ch: i for i, ch in enumerate(chars)}
num_to_char = {i: ch for i, ch in enumerate(chars)}
data = torch.tensor([char_to_num[ch] for ch in text])

# 2. Pick random practice pieces
def get_batch():
    starts = torch.randint(len(data) - block_size, (batch_size,)).tolist()
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x, y

# 3. The GPT model
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_table = nn.Embedding(len(chars), size)    # which character
        self.position_table = nn.Embedding(block_size, size) # which position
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
        return self.output(h)   # a score for every possible next character

model = GPT()
print("Model size:", sum(p.numel() for p in model.parameters()), "numbers")

# 4. Training
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

for step in range(steps + 1):
    x, y = get_batch()
    scores = model(x)
    loss = F.cross_entropy(scores.view(-1, len(chars)), y.reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print("step", step, "loss", round(loss.item(), 3))

# 5. Save what it learned
torch.save(model.state_dict(), "gpt.pt")

# 6. Write new text
model.eval()
context = torch.tensor([[char_to_num["t"]]])

with torch.no_grad():
    for _ in range(200):
        scores = model(context[:, -block_size:])
        chances = F.softmax(scores[:, -1, :], dim=-1)
        next_num = torch.multinomial(chances, 1)
        context = torch.cat([context, next_num], dim=1)

print("\nYour GPT writes:")
print("".join(num_to_char[n] for n in context[0].tolist()))
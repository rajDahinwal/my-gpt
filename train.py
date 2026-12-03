import torch
import torch.nn as nn
import torch.nn.functional as F
from block import Block

torch.manual_seed(1)

# Settings
block_size = 128
batch_size = 32
size = 128
num_heads = 4
num_layers = 4
steps = 3000

# 1. Text and tokeniser
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
char_to_num = {ch: i for i, ch in enumerate(chars)}
num_to_char = {i: ch for i, ch in enumerate(chars)}
data = torch.tensor([char_to_num[ch] for ch in text])

split = int(0.9 * len(data))
train_data = data[:split]   # 90% for learning
val_data = data[split:]     # 10% for testing

# 2. Pick random practice pieces
def get_batch(source):
    starts = torch.randint(len(source) - block_size, (batch_size,)).tolist()
    x = torch.stack([source[i:i + block_size] for i in starts])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])
    return x, y

# 3. The GPT model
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

def get_loss(source):
    x, y = get_batch(source)
    scores = model(x)
    return F.cross_entropy(scores.view(-1, len(chars)), y.reshape(-1))

model = GPT()
print("Characters in text:", len(text))
print("Model size:", sum(p.numel() for p in model.parameters()), "numbers")

# 4. Training
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

for step in range(steps + 1):
    loss = get_loss(train_data)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        with torch.no_grad():
            val_loss = get_loss(val_data)
        print("step", step, "train", round(loss.item(), 3), "test", round(val_loss.item(), 3))

# 5. Save what it learned
torch.save(model.state_dict(), "bigger_gpt.pt")

# 6. Write new text
model.eval()
context = torch.tensor([[char_to_num["\n"]]])

with torch.no_grad():
    for _ in range(500):
        scores = model(context[:, -block_size:])
        chances = F.softmax(scores[:, -1, :], dim=-1)
        next_num = torch.multinomial(chances, 1)
        context = torch.cat([context, next_num], dim=1)

print("\nYour GPT writes:")
print("".join(num_to_char[n] for n in context[0].tolist()))
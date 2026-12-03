import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1)

# 1. Text and tokeniser
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
char_to_num = {ch: i for i, ch in enumerate(chars)}
num_to_char = {i: ch for i, ch in enumerate(chars)}
data = torch.tensor([char_to_num[ch] for ch in text])

# 2. Inputs and correct answers
x = data[:-1]   # every character except the last
y = data[1:]    # the character that follows each one

# 3. The model: a table of scores
table = nn.Embedding(len(chars), len(chars))

# 4. Write new text, one character at a time
def generate(length):
    current = char_to_num["t"]
    result = "t"
    for _ in range(length):
        scores = table(torch.tensor(current))
        chances = F.softmax(scores, dim=0)
        current = torch.multinomial(chances, 1).item()
        result += num_to_char[current]
    return result

print("BEFORE training:")
print(generate(100))

# 5. Training
optimizer = torch.optim.AdamW(table.parameters(), lr=0.1)

for step in range(301):
    scores = table(x)                 # guess
    loss = F.cross_entropy(scores, y) # measure the mistake
    optimizer.zero_grad()             # clear old corrections
    loss.backward()                   # find how to improve
    optimizer.step()                  # improve the table

    if step % 50 == 0:
        print("step", step, "loss", round(loss.item(), 3))

print("AFTER training:")
print(generate(100))
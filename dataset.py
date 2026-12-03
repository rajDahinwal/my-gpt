# 1. Read the text
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2. Tokeniser (from Lesson 1)
chars = sorted(set(text))
char_to_num = {ch: i for i, ch in enumerate(chars)}
num_to_char = {i: ch for i, ch in enumerate(chars)}

# 3. Turn the whole text into numbers
data = [char_to_num[ch] for ch in text]

# 4. How many characters the model can see at once
block_size = 12

# 5. Take one piece of text, and the same piece shifted by one
x = data[0:block_size]
y = data[1:block_size + 1]

# 6. Show each practice example
for i in range(block_size):
    seen = x[:i + 1]
    answer = y[i]
    seen_text = "".join(num_to_char[n] for n in seen)
    print(repr(seen_text), "->", repr(num_to_char[answer]))
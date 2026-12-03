# 1. Read our text file
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2. Find every unique character
chars = sorted(set(text))
print("Characters:", chars)
print("How many:", len(chars))

# 3. Give each character a number, and the reverse
char_to_num = {ch: i for i, ch in enumerate(chars)}
num_to_char = {i: ch for i, ch in enumerate(chars)}

# 4. Text -> numbers
def encode(s):
    return [char_to_num[ch] for ch in s]

# 5. Numbers -> text
def decode(numbers):
    return "".join(num_to_char[n] for n in numbers)

# 6. Test it
sample = text[:12]
print("Original:", sample)
print("Encoded:", encode(sample))
print("Decoded:", decode(encode(sample)))
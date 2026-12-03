# My Small GPT

A small character-level GPT-style language model built with PyTorch,
as a guided learning project with help from an AI assistant.

## What it covers
Tokenisation, attention, Transformer blocks, training and text generation.

## How to run (Windows)
```
py -m pip install -r requirements.txt
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -OutFile "input.txt"
py train.py
py generate.py
```

## Notes
Training data is the Tiny Shakespeare file from Andrej Karpathy's char-rnn repository.
The output imitates the style but often does not make sense.
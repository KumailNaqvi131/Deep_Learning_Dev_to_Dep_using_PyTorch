"""
Chapter 4 — Real-world data representation using tensors
Topic 5: Representing text: one-hot characters and words (book sections 4.5.1-4.5.3)

Networks work on numbers, so we turn text into tensors:
  * characters: one row per character, one column per possible character (ASCII: 128)
  * words: one row per word, one column per word in the vocabulary

By default we use a short public-domain excerpt of Pride and Prejudice. For the whole
novel, download https://www.gutenberg.org/files/1342/1342-0.txt and pass --text.

Run:
    python 05_text_one_hot.py
    python 05_text_one_hot.py --text 1342-0.txt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from common.datasets_p1 import get_pride_text

parser = argparse.ArgumentParser()
parser.add_argument("--text", default=None)
args = parser.parse_args()

with open(args.text or get_pride_text(), encoding="utf8") as f:
    text = f.read()

lines = text.split("\n")
line = lines[200] if len(lines) > 200 and args.text else lines[-2]   # the book uses line 200
print("Our line:", repr(line))

# 4.5.2 One-hot encoding characters --------------------------------------------------------------
letter_t = torch.zeros(len(line), 128)      # 128 = number of ASCII characters
print("letter_t:", tuple(letter_t.shape))
for i, letter in enumerate(line.lower().strip()):
    letter_index = ord(letter) if ord(letter) < 128 else 0     # e.g. curly quotes -> 0
    letter_t[i][letter_index] = 1
print("one-hot row for the first character:", letter_t[0].nonzero().flatten().tolist(),
      "->", repr(chr(letter_t[0].argmax().item())))


# 4.5.3 One-hot encoding whole words ------------------------------------------------------------
def clean_words(input_str):
    punctuation = '.,;:"!?”“_-'
    word_list = input_str.lower().replace("\n", " ").split()
    word_list = [word.strip(punctuation) for word in word_list]
    return word_list


words_in_line = clean_words(line)
print("\nwords:", words_in_line)

word_list = sorted(set(clean_words(text)))                     # the vocabulary
word2index_dict = {word: i for (i, word) in enumerate(word_list)}
print("vocabulary size:", len(word2index_dict), "| index of 'impossible':", word2index_dict["impossible"])

word_t = torch.zeros(len(words_in_line), len(word2index_dict))
for i, word in enumerate(words_in_line):
    word_index = word2index_dict[word]
    word_t[i][word_index] = 1
    print(f"{i:2} {word_index:4} {word}")
print("word_t:", tuple(word_t.shape), "-> mostly zeros; grows with the vocabulary")

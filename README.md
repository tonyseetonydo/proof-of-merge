# Proof of Merge

This repo is a language model. It has two files, and neither of them holds a
single weight.

```
git clone https://github.com/tonyseetonydo/proof-of-merge
cd proof-of-merge
python3 run.py "Once upon a time"
```

prints a short children's story, written one token at a time by a small GPT.
You need `git` and `python3`. There is nothing to install. Clone the full
history: a shallow clone (`--depth`) leaves out the model.

`python3 run.py "<your prompt>" <seed>` repeats a story exactly.

## Where the model is

Look at the commit list. The oldest 81,024 commits change no files. Each one
was mined: its message ends in an invisible run of spaces and tabs, changed
over and over (about 268 million tries per commit on average) until the first
7 characters of the commit's hash came out as wanted. Those 81,024 × 7 hex
characters are the model: 284 KB of tokenizer and weights.

| Commits | What their first 7 hash characters hold |
|---|---|
| 1 to 768 | the tokenizer: one merge rule per commit, written as two 3-digit token IDs |
| 769 to 20,224 | token embedding: 1,024 rows of 64 weights, 19 commits per row |
| 20,225 to 22,656 | position embedding: 128 rows |
| 22,657 to 81,024 | 4 transformer blocks: 768 rows each |

A row is a 16-bit float scale (4 hex digits) followed by 64 weights of one
byte each (2 hex digits), `weight = (byte - 128) × scale`, then one unused
zero. That is 133 digits, exactly 19 commits. The commit messages say which
row a commit belongs to. The decoder never reads them.

`run.py` lists the hashes oldest first (`git log --reverse --format=%H`), keeps
the first 81,024 and the first 7 characters of each, rebuilds the tokenizer
and all 4,224 rows, and runs the model in plain Python. Commits after the
first 81,024, like the one that added these two files, are ignored.

## The model

- A GPT with 4 blocks, width 64, 4 attention heads, context of 128 tokens.
- 270,336 weights, stored at 8 bits each.
- A byte-level BPE tokenizer with 1,024 tokens: the 256 bytes plus 768 merges.
- Trained from scratch on TinyStories (Eldan and Li, 2023), a dataset of
  short stories written in simple English for testing very small models.

It writes simple sentences in the style of the stories it read and loses the
plot after a few of them. It cannot answer questions. It only continues text.

The plan was 4 bits per weight, one hex character each. At this size that cost
too much: held-out loss rose from 2.24 to 2.49 nats per token, even after
training with the rounding in place, and the stories got visibly worse. At 8
bits the loss is 2.24, the same as the unrounded model.

## Mining

Mining a commit means trying nonces until SHA-1 cooperates. Each extra
character costs 16 times more tries, which is why it stops at 7: that is what
GitHub shows, and all 40 characters would take about 10^48 tries per commit.
The whole repo took about 2.2 × 10^13 SHA-1 computations, about ten minutes
on one GPU.

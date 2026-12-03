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

## What it writes

Four stories, picked from seeds 1 to 4 of each prompt. The same command prints
the same story on any machine.

```
$ python3 run.py "Once upon a time" 4
Once upon a time, there was a young bird named Bob. Bob loved to sing song. He was so excited. He was a little scared, but he liked to grow bigger and strong. He could help people but he always sat down to be nice.
He forgot about the day he had many big egs. He and his friends were the best of friends. They learned that jokes and things can happen and learn to be kind and helped you.
```

```
$ python3 run.py "Lily and her mom went to the" 4
Lily and her mom went to the kitchen. They saw a big red ball in the yard. They wanted to play with the ball, but it was too late. Tom started to cry. They tried away, hear a loud noise. They did not want to be empty. They did not want to stop, but he was too late.
They tried and tried. They did not know that the ball was okay. The ball couldn't bloom Ben's back. They both played with their toys again. ...
```

```
$ python3 run.py "Once upon a time" 3
Once upon a time, there was a naughty bee. Beebook lived in a lazy place on the lazy behind. The bee and his dad made a long sound and faster than before. The bee and his dad learned that sharing made things on the lazy bee.
```

```
$ python3 run.py "One day, a big storm" 1
One day, a big storm named Tim had a toy phone. The toy gun was strong and brave. Tim wanted to help the rope making it safe, but it said, "You are too high!" Tim told his mom, "No, we can't try a toy." His mom did not want to be friendly. So, Tim was stuck, but he said he was sad.
At the end of the day, Tim didn't want to be happy again, but alone else forever. That was the best day ever. The moral of the story is to always help others and not pick it over
```

Prompts that suit it start like a children's story: "Tom and his dog",
"The little bird", "Mom said, \"", "One day, a little girl named Lily".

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

## How good is it

On the 27,630 held-out stories of the TinyStories validation set:

| | |
|---|---|
| Perplexity per token | 9.45 |
| Perplexity per word | 26.6 |
| Bits per byte | 0.953 |

Given a right and a wrong version of a sentence, it picks the right one:

| | |
|---|---|
| he or she after a name ("Tom… he", "Lily… she") | 36 of 36 |
| subject and verb agreement ("the dogs are") | 12 of 12 |
| a made-up name ("Zorba") again, 8 sentences later | 11 of 12 |
| common sense ("fish swim in the water", not "the sky") | 7 of 12, about chance |

So it has learned grammar and can copy names from what it has read, but it
knows story words rather than the world: it happily lets the sun come out at
night. It cannot do arithmetic, and outside children's stories it is lost: on
Python code it does worse than guessing bytes at random.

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

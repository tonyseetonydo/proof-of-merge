"""Proof of Merge: a language model stored in this repo's commit hashes.

The oldest 81,024 commits hold no files. The first 7 characters of each of
their hashes were chosen by brute force, and together they spell out a
tokenizer and a small GPT trained on children's stories, one byte per weight.
This script reads the hashes back and runs the model in plain Python.

Run:  python3 run.py "Once upon a time" [seed]
Needs a full clone: a shallow clone (--depth) leaves out the history, and the
history is the model.
"""
import math
import random
import struct
import subprocess
import sys
import time
from operator import mul
from pathlib import Path

CHARS = 7                                                      # hex characters mined per commit
N_MERGES, WIDTH, CONTEXT, BLOCKS, HIDDEN = 768, 64, 128, 4, 256
VOCAB = 256 + N_MERGES                                         # 1,024
ROWS = VOCAB + CONTEXT + BLOCKS * (4 * WIDTH + 2 * HIDDEN)     # 4,224
PER_MERGE = -(-6 // CHARS)                                     # commits per merge record
PER_ROW = -(-(4 + 2 * WIDTH) // CHARS)                         # commits per row record
N_COMMITS = N_MERGES * PER_MERGE + ROWS * PER_ROW              # 81,024 at 7 characters


def read_hashes():
    log = subprocess.run(["git", "log", "--reverse", "--format=%H"], cwd=Path(__file__).parent,
                         capture_output=True, text=True, check=True).stdout.split()
    if len(log) < N_COMMITS:
        sys.exit(f"Found {len(log):,} commits but the model needs {N_COMMITS:,}. "
                 "Clone the full history, without --depth.")
    return [h[:CHARS] for h in log[:N_COMMITS]]


def load(mined):
    """Seven-character strings, oldest first -> (vocab, rank, model)."""
    vocab = [bytes([i]) for i in range(256)]                   # tokens 0-255 are the single bytes
    rank = {}
    for n in range(N_MERGES):
        record = "".join(mined[n * PER_MERGE:(n + 1) * PER_MERGE])
        left, right = int(record[0:3], 16), int(record[3:6], 16)
        rank[(left, right)] = n                                # earlier merges are applied first
        vocab.append(vocab[left] + vocab[right])

    rows = []
    start = N_MERGES * PER_MERGE
    for r in range(ROWS):
        record = "".join(mined[start + r * PER_ROW:start + (r + 1) * PER_ROW])
        scale = struct.unpack(">e", bytes.fromhex(record[:4]))[0]
        rows.append([(int(record[i:i + 2], 16) - 128) * scale for i in range(4, 4 + 2 * WIDTH, 2)])

    it = iter(rows)
    take = lambda n: [next(it) for _ in range(n)]
    tok, pos = take(VOCAB), take(CONTEXT)
    blocks = [dict(Q=take(WIDTH), K=take(WIDTH), V=take(WIDTH), O=take(WIDTH), up=take(HIDDEN), down=take(HIDDEN))
              for _ in range(BLOCKS)]
    return vocab, rank, (tok, pos, blocks)


def encode(text, rank):
    ids = list(text.encode())
    while len(ids) > 1:
        pair = min(zip(ids, ids[1:]), key=lambda p: rank.get(p, N_MERGES))
        if pair not in rank:
            break
        new, out, i = 256 + rank[pair], [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(new)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def matvec(matrix, x):
    return [sum(map(mul, row, x)) for row in matrix]


def norm(x):
    size = math.sqrt(sum(v * v for v in x) / len(x)) + 1e-6
    return [v / size for v in x]


def step(model, cache, token, position):
    """One token in, 1,024 scores out. `cache` holds each block's keys and values so far."""
    tok, pos, blocks = model
    x = [a + b for a, b in zip(tok[token], pos[position])]
    for blk, (keys, values) in zip(blocks, cache):
        h = norm(x)
        q, k, v = matvec(blk["Q"], h), matvec(blk["K"], h), matvec(blk["V"], h)
        keys.append(k)
        values.append(v)
        mixed = []
        for a in range(0, WIDTH, 16):                          # 4 heads, 16 numbers each
            scores = [sum(map(mul, q[a:a + 16], kk[a:a + 16])) / 4 for kk in keys]
            top = max(scores)
            w = [math.exp(s - top) for s in scores]
            total = sum(w)
            mixed += [sum(wi * vv[a + j] for wi, vv in zip(w, values)) / total for j in range(16)]
        x = [a + b for a, b in zip(x, matvec(blk["O"], mixed))]
        hidden = [max(0.0, u) for u in matvec(blk["up"], norm(x))]
        for u, row in zip(hidden, blk["down"]):
            if u:
                x = [a + u * b for a, b in zip(x, row)]
    return matvec(tok, norm(x))


def generate(prompt, vocab, rank, model, rng, temperature=0.8):
    """Yields the bytes of each new token. Stops at the story separator (token 0) or a full context.

    Tokens often span a space ("ted to "), so the prompt's last word and the space before it are
    taken back, and the model writes them again with the tokens it prefers, spelling the same text.
    The token that finishes them must also run past the prompt ("and " rather than a bare "and").
    Otherwise "Ben was sad because" is stuck as be|ca|u|se and tends to grow into "becauseful".
    """
    ids = [0] + encode(prompt, rank)                           # token 0 marks the start of a story
    if len(ids) >= CONTEXT:
        sys.exit(f"The prompt is {len(ids) - 1} tokens long. The model sees at most {CONTEXT - 1}.")
    tail = b""
    while len(ids) > 1 and b" " not in tail.rstrip():
        tail = vocab[ids.pop()] + tail
    cache = [([], []) for _ in range(BLOCKS)]
    for position, token in enumerate(ids):
        scores = step(model, cache, token, position)
    while position < CONTEXT - 1:
        allowed = [i for i in range(VOCAB) if vocab[i] != tail and (vocab[i].startswith(tail) or tail.startswith(vocab[i]))]
        allowed = allowed or [vocab.index(tail)]                # a lone byte that nothing extends
        top = max(scores[i] for i in allowed)
        token = rng.choices(allowed, [math.exp((scores[i] - top) / temperature) for i in allowed])[0]
        if token == 0:
            return
        yield vocab[token][len(tail):]                         # only text beyond the prompt
        tail = tail[len(vocab[token]):]
        position += 1
        scores = step(model, cache, token, position)


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time"
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else None)

    t0 = time.perf_counter()
    mined = read_hashes()
    vocab, rank, model = load(mined)
    first_row = N_MERGES * PER_MERGE + 1
    print(f"read {N_COMMITS:,} commit hashes in {time.perf_counter() - t0:.2f} s "
          f"({N_COMMITS * CHARS * 4 // 8000} KB of model, {CHARS} characters per commit)\n"
          f"tokenizer  {N_MERGES} merges     commits 1 to {N_MERGES * PER_MERGE:,}\n"
          f"weights    {ROWS:,} rows   commits {first_row:,} to {N_COMMITS:,}\n", file=sys.stderr)

    out = sys.stdout.buffer
    out.write(prompt.encode())
    out.flush()
    for piece in generate(prompt, vocab, rank, model, rng):
        out.write(piece)
        out.flush()
    out.write(b"\n")

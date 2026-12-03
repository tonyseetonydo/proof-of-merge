"""Prints made-up names from a letter-pair table stored in this repo's commit hashes.

The first 135 commits were mined so that the first 7 hex characters of their
hashes spell the table: 27 rows (one per letter, plus "." for the start and end
of a name), each a 16-bit float scale and 27 one-digit weights, 5 commits a row.

Run: python3 names.py
"""
import math
import random
import struct
import subprocess

LETTERS = ".abcdefghijklmnopqrstuvwxyz"
CHARS, COMMITS_PER_ROW = 7, 5
N_COMMITS = len(LETTERS) * COMMITS_PER_ROW


def read_table(hashes):
    mined = [h[:CHARS] for h in hashes[:N_COMMITS]]
    table = []
    for i in range(0, N_COMMITS, COMMITS_PER_ROW):
        record = "".join(mined[i:i + COMMITS_PER_ROW])
        scale = struct.unpack(">e", bytes.fromhex(record[:4]))[0]
        table.append([(int(d, 16) - 8) * scale for d in record[4:4 + len(LETTERS)]])
    return table


def make_name(table, rng):
    name, letter = "", 0
    while True:
        letter = rng.choices(range(len(LETTERS)), [math.exp(w) for w in table[letter]])[0]
        if letter == 0:
            return name.capitalize()
        name += LETTERS[letter]


if __name__ == "__main__":
    log = subprocess.run(["git", "log", "--reverse", "--format=%H"], capture_output=True, text=True, check=True)
    table = read_table(log.stdout.split())
    rng = random.Random()
    names = []
    while len(names) < 12:
        name = make_name(table, rng)
        if 3 <= len(name) <= 8:
            names.append(name)
    print("\n".join(names))

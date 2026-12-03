# Proof of Merge: toy

A name generator stored in commit hashes.

```
python3 names.py
```

prints a dozen made-up names. `names.py` uses only the Python standard library
and reads nothing but this repo's history.

## How it works

The model is a 27 × 27 table of letter pairs (26 letters plus one mark for the
start and end of a name) learned from a list of 1,300 first names. Row `a`,
column `b` says how likely letter `b` is to follow letter `a`.

The first 135 commits in this repo hold no files. Each one was mined: its
message ends in a line of spaces and tabs, changed until the first 7 hex
characters of the commit hash came out as wanted. Those 135 × 7 characters are
the table. Each row is 4 hex digits of 16-bit float scale followed by one hex
digit per weight, `weight = (digit - 8) × scale`, padded to 35 digits and spread
over 5 commits.

`names.py` lists the hashes oldest first (`git log --reverse --format=%H`),
keeps the first 135, rebuilds the table from their first 7 characters, and
samples names one letter at a time. Commits after the first 135, like the one
that added this file, are ignored.

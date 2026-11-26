# IP records

| Date | Covers | Type | Record hash | Signer | Tag |
|---|---|---|---|---|---|
| 2026-11-26 | Commit `807f4ad`: a Python tool-calling agent loop, model adapters and evaluation harness, source, tests and documentation. No authorship claimed in third-party libraries, provider APIs and the models. | software, hash-only | [`f7e8bcbb264e734f65254164bd2b1b7d569a6ec221f686d9c05ac3e88f4d6c25`](https://iptrust.org/v/f7e8bcbb264e734f65254164bd2b1b7d569a6ec221f686d9c05ac3e88f4d6c25) | Gregory J. Ward | `ip-2026-11-26` |
| 2026-11-26 | Commit `60ba1b8`: a Python tool-calling agent loop, model adapters and evaluation harness, source, tests and documentation; revision with approval-by-default tools, strict results and cut-off handling. No authorship claimed in third-party libraries, provider APIs and the models. | software, hash-only | [`1a9deab2febda22242cd09e71e9c58e296bf1cb9dc170d89c1a01c600fd005d0`](https://iptrust.org/v/1a9deab2febda22242cd09e71e9c58e296bf1cb9dc170d89c1a01c600fd005d0) | Gregory J. Ward | `ip-2026-11-26-2` |

A record is evidence that the committed content existed by the time of its anchor and that the signer made
the statement; it does not create or register any right. Anchoring completes some hours after submission.
Files under `third_party/`, where present, are not part of the record.

## Verifying

The commands below show the first record. For a later one, use its record hash and tag from the table.

Verification needs the evidence package for the record, which the author holds and which is not committed
here. With it in `.iptrust/`:

```
git worktree add /tmp/at-tag-llm-tooling-lab ip-2026-11-26
cp -r .iptrust /tmp/at-tag-llm-tooling-lab/
(cd /tmp/at-tag-llm-tooling-lab && iptrust2 verify f7e8bcbb264e734f65254164bd2b1b7d569a6ec221f686d9c05ac3e88f4d6c25 --fetch-headers)
git worktree remove --force /tmp/at-tag-llm-tooling-lab
```

Expect `verdict: valid` and `content: matched` once both chains have anchored.

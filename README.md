# Mining Pool Simulator

**A Monte-Carlo lab that pits PPS, PROP, and PPLNS reward schemes head-to-head so you can *see* who eats the luck.**

## What this is

Proof-of-Work miners rarely mine alone. They join a **mining pool**, contribute
**shares** (easy near-miss hashes that prove work), and split the occasional real
block reward. *How* that reward is split is a genuine distributed-systems design
problem with real economic consequences: some schemes give miners a steady
paycheck, others expose them to variance, and some can be gamed by "pool hopping".
This project is an educational simulator that implements the three classic payout
schemes -- **PPS** (Pay Per Share), **PROP** (Proportional), and **PPLNS** (Pay Per
Last N Shares) -- and quantitatively compares their fairness, income variance, and
how pool **luck** flows to miners vs. the pool operator.

## How it works

A pool must collect, on average, `D = network_difficulty / share_difficulty`
shares to find one block worth `block_reward`. The simulator models this
statistically (no real hashing): each submitted share is picked from a miner in
proportion to hashpower, and is independently a real block with probability
`1/D` (a Bernoulli trial). It streams shares until `num_blocks` blocks are found,
settling each scheme as it goes:

- **PPS** -- every share pays a fixed `block_reward / D` the instant it's accepted,
  block or no block. Miner income is perfectly steady; the **pool operator absorbs
  all variance** (it may pay out more than it mints during an unlucky streak).
- **PROP** -- when a block is found, `block_reward` is split pro-rata across every
  share in **that round** (since the last block):
  `payout_i = block_reward * shares_i / total_round_shares`. Conserves the reward
  exactly, but a miner's value-per-share depends on round length, so miners carry
  the luck -- and can "hop" to whichever pool is early in a round.
- **PPLNS** -- when a block is found, `block_reward` is split across the **last N
  shares** the pool has seen, ignoring round boundaries:
  `payout_i = block_reward * shares_i_in_window / N`. This sliding window makes
  pool hopping unprofitable and smooths variance; larger `N` -> smoother.

Two numbers make the comparison sharp:

- **Aggregate luck** `= (blocks * D) / total_shares`. Above 1.0 = the pool found
  blocks with fewer shares than expected (lucky); below 1.0 = unlucky.
- **Payout variance** measured as the **coefficient of variation (CV = stddev/mean)**
  of the payout *per share*. Theory predicts `CV(PPS)=0 < CV(PPLNS) ~ sqrt(D/N) <
  CV(PROP) ~ sqrt(ln D - 1)`, and the simulator reproduces exactly that ordering.
  All three schemes share the *same* expected value per share (`= block_reward/D`);
  they differ only in variance.

## Features

- Three fully-implemented payout schemes (PPS, PROP, PPLNS) settled share-by-share.
- Configurable miners with arbitrary (un-normalized) hashpower weights.
- Exact **reward-conservation** accounting for PROP and PPLNS.
- **Fairness ratio** per miner per scheme (earnings share / hashpower share).
- **Income-variance** comparison via per-share coefficient of variation.
- **Pool luck** and **PPS pool operator P/L** so you can watch who carries the risk.
- Reproducible via an explicit PRNG seed; ASCII-only report (Windows-safe).
- 16-test `unittest` suite verifying conservation, fairness, variance ordering,
  luck identities, determinism, and edge cases.

## Tech stack

- **Python 3.8+**, standard library only (`random`, `math`, `collections`,
  `dataclasses`, `argparse`, `secrets`/`os` for the correct-secret-material demo).
- No third-party dependencies.

## Installation

```bash
git clone https://github.com/arpitgupta369/mining-pool-simulator.git
cd mining-pool-simulator
python --version   # 3.8 or newer; nothing else to install
```

## Usage

Run the built-in 4-miner demo (Ada 50%, Bo 30%, Cy 15%, Di 5%; D=1000, 200 blocks):

```bash
python mining_pool.py --demo
```

Expected output:

```
=== Mining Pool Reward Scheme Simulator ===
Network difficulty : 1000 shares/block (expected)
Block reward       : 50.0000
PPS rate/share     : 0.050000  (= reward / difficulty)
PPLNS window (N)    : 2000 shares
Blocks mined       : 200
Total shares       : 210770  (expected 200000)
Aggregate luck     : 0.949x  (expected/actual shares; >1 = lucky pool)

Per-miner earnings vs contributed hashpower
--------------------------------------------------------------------
Miner     Hash%    Shares         PPS        PROP       PPLNS
Ada      50.00%    105929   5296.4500   5012.2213   5017.9987
Bo       30.00%     63022   3151.1000   3012.9678   2995.7267
Cy       15.00%     31344   1567.2000   1487.6779   1486.7047
Di        5.00%     10475    523.7500    487.1330    499.5699

Fairness ratio  (earnings share / hashpower share; 1.000 = perfectly fair)
--------------------------------------------------------------------
Miner          PPS       PROP      PPLNS
Ada          1.005      1.002      1.004
Bo           0.997      1.004      0.999
Cy           0.991      0.992      0.991
Di           0.994      0.974      0.999

Income variance -- payout per share (coefficient of variation)
--------------------------------------------------------------------
  PPS   CV = 0.000   (fixed per share -> miners get predictable income)
  PROP  CV = 2.204   (share value depends on round length -> luck exposure)
  PPLNS CV = 0.829   (smoothed over N shares -> between PPS and PROP)

Reward conservation & who carries the luck
--------------------------------------------------------------------
  Block rewards minted        : 10000.0000
  PROP  total paid to miners  : 10000.0000   [OK]
  PPLNS total paid to miners  : 10000.0000   [OK]
  PPS   total paid to miners  : 10538.5000
  PPS   pool operator P/L     : -538.5000   (loss -- pool, not miners, eats the luck)
```

Read the story in the numbers: this run was **unlucky** (0.949x -- it took ~211k
shares instead of ~200k). Under PROP/PPLNS the miners simply split the 10,000 that
was actually minted. Under **PPS** the miners still got paid `0.05` for every one
of those extra shares (Ada earned 5,296, *more* than her fair slice of the mint),
and the **pool operator ate a -538.50 loss**. That is the whole point of PPS.

Tweak the experiment with flags, and run the tests:

```bash
python mining_pool.py --blocks 500 --difficulty 2000 --pplns-n 8000 --seed 7
python -m unittest -v test_mining_pool
```

## Project structure

```
mining-pool-simulator/
|-- mining_pool.py        # core: Miner, PoolSimulator, PPS/PROP/PPLNS, report, CLI
|-- test_mining_pool.py   # 16 unittest checks (conservation, fairness, variance, luck)
|-- README.md
|-- LICENSE               # MIT
`-- .gitignore
```

## Security / Educational disclaimer

**This is an educational / reference implementation for learning about mining-pool
economics. It is NOT audited, NOT constant-time, and NOT for production use or the
management of real funds.** It simulates the *statistics* of share submission and
block discovery; it does not compute real proof-of-work, validate blocks, or move
money. Parameters are deliberately small (e.g. difficulty of hundreds/thousands
instead of the ~10^13+ of real Bitcoin) so runs finish in seconds -- the payout
*algorithms* are the real, correct thing; only the scale is a toy. The code uses
`random.Random(seed)` for reproducible Monte-Carlo draws, which is appropriate
because it generates **no** cryptographic material; for real keys/nonces/secrets
you must use `secrets` / `os.urandom` (the `secure_nonce()` helper shows the correct
pattern). Do not treat any output here as investment or operational advice.

---

Built by **Arpit Gupta** - [GitHub](https://github.com/arpitgupta369) . [LinkedIn](https://linkedin.com/in/arpit-gupta-060b302a7/)

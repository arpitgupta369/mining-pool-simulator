#!/usr/bin/env python3
"""
mining_pool.py -- Mining-pool reward-scheme simulator (PPS / PROP / PPLNS).

EDUCATIONAL Monte-Carlo simulation of how a Bitcoin-style mining pool splits
block rewards among miners who contribute "shares". It does NOT compute real
proof-of-work hashes; it models the *statistics* of share submission and block
discovery so we can compare the fairness and income variance of three classic
payout schemes, and see how pool "luck" flows to different parties.

Background
----------
A pool coordinates many small miners. Each miner repeatedly hashes block
templates. A hash below the *share target* (easy) is a "share" -- proof the
miner is working. A hash below the far harder *network target* is an actual
block worth `block_reward`. On expectation the pool must collect `D` shares to
find one block, where D = network_difficulty / share_difficulty. We model each
share as a Bernoulli(1/D) trial for "is this share also a block?".

Payout schemes implemented
--------------------------
  PPS  (Pay Per Share)      : miner is paid a FIXED `block_reward / D` for every
                              share, immediately, whether or not a block is ever
                              found. The pool operator absorbs all luck/variance.
  PROP (Proportional)       : when a block is found, `block_reward` is split
                              across every share submitted *in that round*
                              (since the previous block), pro-rata. Miners are
                              exposed to round-length (luck) variance and the
                              scheme is vulnerable to "pool hopping".
  PPLNS(Pay Per Last N)     : when a block is found, `block_reward` is split
                              across the last `N` shares seen by the pool
                              (a sliding window that ignores round boundaries).
                              Resistant to pool hopping; variance is tunable via N.

SECURITY / RANDOMNESS NOTE
--------------------------
This module deliberately uses `random.Random(seed)` for the Monte-Carlo draws:
a *simulation* needs a reproducible pseudo-random stream, and it produces NO
keys, nonces, or secrets. NEVER use the `random` module for cryptographic
material. For real secret/nonce generation use `secrets` / `os.urandom`
(see `secure_nonce()` below for the correct pattern).
"""

import argparse
import math
import os
import secrets
from collections import deque
from dataclasses import dataclass, field
import random


def secure_nonce(nbytes: int = 16) -> bytes:
    """Correct pattern for REAL secret material -- shown for contrast only.

    The simulation itself never calls this. If you ever need a key/nonce/salt,
    use os.urandom / secrets like this, NOT the `random` module.
    """
    return secrets.token_bytes(nbytes)  # backed by os.urandom (CSPRNG)


@dataclass
class Miner:
    """A pool participant with a relative hashpower weight (need not sum to 1)."""
    name: str
    hashpower: float


@dataclass
class SimResult:
    miners: list
    block_reward: float
    difficulty: int
    pplns_n: int
    pps_rate: float
    blocks: int
    total_shares: int
    shares_per_miner: list
    earn_pps: list
    earn_prop: list
    earn_pplns: list
    round_lengths: list
    # per-share payout series (one entry per submitted share) for variance study
    pay_pps: list
    pay_prop: list
    pay_pplns: list

    # -- derived helpers -------------------------------------------------
    @property
    def aggregate_luck(self) -> float:
        """Pool 'luck' the way pools report it over a period:
        expected shares / actual shares = (blocks * D) / total_shares.
        > 1.0 means the pool found blocks faster than expected (lucky)."""
        return (self.blocks * self.difficulty) / self.total_shares

    @property
    def pps_pool_pl(self) -> float:
        """PPS pool operator profit/loss = reward earned - reward paid out.
        Positive when lucky (found blocks cheaply), negative when unlucky."""
        earned = self.blocks * self.block_reward
        paid = self.total_shares * self.pps_rate
        return earned - paid

    def hashfrac(self, i: int) -> float:
        tot = sum(m.hashpower for m in self.miners)
        return self.miners[i].hashpower / tot


class PoolSimulator:
    """Share-by-share Monte-Carlo simulation of a mining pool."""

    def __init__(self, miners, network_difficulty, block_reward=50.0,
                 pplns_n=None, seed=None):
        if not miners:
            raise ValueError("need at least one miner")
        if int(network_difficulty) < 1:
            raise ValueError("network_difficulty must be >= 1")
        self.miners = list(miners)
        self.D = int(network_difficulty)
        self.block_reward = float(block_reward)
        # Default PPLNS window = 2 * difficulty (a common choice; larger N -> smoother).
        self.N = int(pplns_n) if pplns_n else 2 * self.D
        if self.N < 1:
            raise ValueError("pplns_n must be >= 1")
        # In PPS every share is worth the block's expected value per share.
        self.pps_rate = self.block_reward / self.D

        weights = [float(m.hashpower) for m in self.miners]
        if any(w < 0 for w in weights):
            raise ValueError("hashpower cannot be negative")
        self._total_w = sum(weights)
        if self._total_w <= 0:
            raise ValueError("total hashpower must be > 0")
        # Cumulative weights for O(#miners) weighted selection.
        self._cum = []
        c = 0.0
        for w in weights:
            c += w
            self._cum.append(c)

        # Monte-Carlo PRNG. `random.Random` is the CORRECT tool here: this is a
        # statistical simulation, not cryptography -- no secrets are produced.
        # A fixed seed makes experiments reproducible. NEVER seed crypto with this.
        self._rng = random.Random(seed)

    def _pick_miner(self) -> int:
        """Return the index of the miner who submits the next share,
        chosen in proportion to hashpower."""
        r = self._rng.random() * self._total_w
        for i, c in enumerate(self._cum):
            if r < c:
                return i
        return len(self.miners) - 1

    def run(self, num_blocks: int) -> SimResult:
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        n = len(self.miners)
        p_block = 1.0 / self.D

        earn_pps = [0.0] * n
        earn_prop = [0.0] * n
        earn_pplns = [0.0] * n
        shares_per_miner = [0] * n

        share_owner = []           # share_id -> miner index
        pay_pps = []               # per-share payout under PPS
        pay_prop = []              # per-share payout under PROP
        pay_pplns = []             # per-share payout under PPLNS (may accumulate)

        round_share_ids = []       # share ids in the current (open) round
        window = deque(maxlen=self.N)   # last-N share ids for PPLNS
        round_lengths = []

        blocks_found = 0
        sid = 0
        while blocks_found < num_blocks:
            m = self._pick_miner()
            share_owner.append(m)
            shares_per_miner[m] += 1

            # PPS: pay a fixed rate the instant the share is accepted.
            earn_pps[m] += self.pps_rate
            pay_pps.append(self.pps_rate)
            pay_prop.append(0.0)    # settled when the round closes
            pay_pplns.append(0.0)   # settled by any block whose window covers it

            round_share_ids.append(sid)
            window.append(sid)

            # Is this share ALSO a valid block? Bernoulli(1/D).
            if self._rng.random() < p_block:
                blocks_found += 1

                # ---- PROP: split the reward over THIS round's shares ----
                rlen = len(round_share_ids)
                round_lengths.append(rlen)
                prop_per_share = self.block_reward / rlen
                for s in round_share_ids:
                    o = share_owner[s]
                    earn_prop[o] += prop_per_share
                    pay_prop[s] += prop_per_share
                round_share_ids = []

                # ---- PPLNS: split the reward over the last-N shares ----
                wlen = len(window)
                pplns_per_share = self.block_reward / wlen
                for s in window:
                    o = share_owner[s]
                    earn_pplns[o] += pplns_per_share
                    pay_pplns[s] += pplns_per_share

            sid += 1

        return SimResult(
            miners=self.miners,
            block_reward=self.block_reward,
            difficulty=self.D,
            pplns_n=self.N,
            pps_rate=self.pps_rate,
            blocks=blocks_found,
            total_shares=sid,
            shares_per_miner=shares_per_miner,
            earn_pps=earn_pps,
            earn_prop=earn_prop,
            earn_pplns=earn_pplns,
            round_lengths=round_lengths,
            pay_pps=pay_pps,
            pay_prop=pay_prop,
            pay_pplns=pay_pplns,
        )


# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------
def coeff_of_variation(xs) -> float:
    """Coefficient of variation = stddev / mean (0 for a constant series).
    Lower CV -> steadier, more predictable payouts."""
    if not xs:
        return 0.0
    m = sum(xs) / len(xs)
    if m == 0:
        return 0.0
    var = sum((x - m) ** 2 for x in xs) / len(xs)
    return math.sqrt(var) / m


# --------------------------------------------------------------------------
# reporting  (ASCII only -- safe for Windows cp1252 consoles)
# --------------------------------------------------------------------------
def format_report(res: SimResult) -> str:
    tot_w = sum(m.hashpower for m in res.miners)
    lines = []
    a = lines.append
    a("=== Mining Pool Reward Scheme Simulator ===")
    a("Network difficulty : %d shares/block (expected)" % res.difficulty)
    a("Block reward       : %.4f" % res.block_reward)
    a("PPS rate/share     : %.6f  (= reward / difficulty)" % res.pps_rate)
    a("PPLNS window (N)    : %d shares" % res.pplns_n)
    a("Blocks mined       : %d" % res.blocks)
    a("Total shares       : %d  (expected %d)" % (res.total_shares, res.blocks * res.difficulty))
    a("Aggregate luck     : %.3fx  (expected/actual shares; >1 = lucky pool)" % res.aggregate_luck)
    a("")

    a("Per-miner earnings vs contributed hashpower")
    a("-" * 68)
    a("%-7s %7s %9s %11s %11s %11s" % ("Miner", "Hash%", "Shares", "PPS", "PROP", "PPLNS"))
    for i, m in enumerate(res.miners):
        a("%-7s %6.2f%% %9d %11.4f %11.4f %11.4f" % (
            m.name,
            100.0 * m.hashpower / tot_w,
            res.shares_per_miner[i],
            res.earn_pps[i],
            res.earn_prop[i],
            res.earn_pplns[i],
        ))
    a("")

    a("Fairness ratio  (earnings share / hashpower share; 1.000 = perfectly fair)")
    a("-" * 68)
    a("%-7s %10s %10s %10s" % ("Miner", "PPS", "PROP", "PPLNS"))
    tot_pps = sum(res.earn_pps)
    tot_prop = sum(res.earn_prop)
    tot_pplns = sum(res.earn_pplns)
    for i, m in enumerate(res.miners):
        hf = m.hashpower / tot_w
        a("%-7s %10.3f %10.3f %10.3f" % (
            m.name,
            (res.earn_pps[i] / tot_pps) / hf if tot_pps else 0.0,
            (res.earn_prop[i] / tot_prop) / hf if tot_prop else 0.0,
            (res.earn_pplns[i] / tot_pplns) / hf if tot_pplns else 0.0,
        ))
    a("")

    cv_pps = coeff_of_variation(res.pay_pps)
    cv_prop = coeff_of_variation(res.pay_prop)
    cv_pplns = coeff_of_variation(res.pay_pplns)
    a("Income variance -- payout per share (coefficient of variation)")
    a("-" * 68)
    a("  PPS   CV = %.3f   (fixed per share -> miners get predictable income)" % cv_pps)
    a("  PROP  CV = %.3f   (share value depends on round length -> luck exposure)" % cv_prop)
    a("  PPLNS CV = %.3f   (smoothed over N shares -> between PPS and PROP)" % cv_pplns)
    a("")

    a("Reward conservation & who carries the luck")
    a("-" * 68)
    minted = res.blocks * res.block_reward
    a("  Block rewards minted        : %.4f" % minted)
    a("  PROP  total paid to miners  : %.4f   [%s]" % (
        tot_prop, "OK" if abs(tot_prop - minted) < 1e-6 else "MISMATCH"))
    a("  PPLNS total paid to miners  : %.4f   [%s]" % (
        tot_pplns, "OK" if abs(tot_pplns - minted) < 1e-6 else "MISMATCH"))
    a("  PPS   total paid to miners  : %.4f" % tot_pps)
    a("  PPS   pool operator P/L     : %+.4f   (%s -- pool, not miners, eats the luck)" % (
        res.pps_pool_pl, "profit" if res.pps_pool_pl >= 0 else "loss"))
    return "\n".join(lines)


def default_demo(blocks=200, difficulty=1000, reward=50.0, pplns_n=None, seed=2026):
    miners = [
        Miner("Ada", 50.0),    # 50% of pool hashpower
        Miner("Bo", 30.0),     # 30%
        Miner("Cy", 15.0),     # 15%
        Miner("Di", 5.0),      # 5%
    ]
    sim = PoolSimulator(miners, difficulty, block_reward=reward,
                        pplns_n=pplns_n, seed=seed)
    return format_report(sim.run(blocks))


def main(argv=None):
    p = argparse.ArgumentParser(description="Mining-pool reward-scheme simulator (PPS/PROP/PPLNS).")
    p.add_argument("--demo", action="store_true", help="run the built-in 4-miner demo")
    p.add_argument("--blocks", type=int, default=200, help="number of blocks to mine")
    p.add_argument("--difficulty", type=int, default=1000, help="expected shares per block (D)")
    p.add_argument("--reward", type=float, default=50.0, help="reward per block")
    p.add_argument("--pplns-n", type=int, default=None, help="PPLNS window size N (default 2*D)")
    p.add_argument("--seed", type=int, default=2026, help="PRNG seed for reproducibility")
    args = p.parse_args(argv)

    if args.demo or True:  # no subcommands -- always render a report
        print(default_demo(blocks=args.blocks, difficulty=args.difficulty,
                            reward=args.reward, pplns_n=args.pplns_n, seed=args.seed))


if __name__ == "__main__":
    main()

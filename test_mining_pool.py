#!/usr/bin/env python3
"""
Correctness tests for the mining-pool reward-scheme simulator.

Run:  python -m unittest -v test_mining_pool
  or: python test_mining_pool.py

These verify the *demonstrated pipeline* is correct:
  * reward conservation  -- PROP and PPLNS distribute exactly one block reward
                            per block; PPS pays exactly rate * total_shares.
  * fairness             -- over a long run every miner's earnings share tracks
                            its hashpower share, for all three schemes.
  * expected value       -- mean payout per share equals the PPS rate in all
                            three schemes (they only differ in *variance*).
  * variance ordering    -- CV(PPS) < CV(PPLNS) < CV(PROP), the whole point.
  * luck accounting      -- PPS pool P/L = minted - paid, and equals zero only
                            when luck is exactly 1.0.
  * determinism & edges  -- same seed -> same result; single miner takes all;
                            hashpower weights need not be normalized.
"""

import unittest

from mining_pool import Miner, PoolSimulator, SimResult, coeff_of_variation


def run(miners, difficulty=500, reward=50.0, blocks=300, pplns_n=None, seed=7):
    sim = PoolSimulator(miners, difficulty, block_reward=reward,
                        pplns_n=pplns_n, seed=seed)
    return sim.run(blocks)


class TestConservation(unittest.TestCase):
    def setUp(self):
        self.miners = [Miner("A", 60), Miner("B", 25), Miner("C", 15)]
        self.res = run(self.miners, difficulty=400, reward=50.0, blocks=250, seed=11)

    def test_prop_conserves_reward_exactly(self):
        minted = self.res.blocks * self.res.block_reward
        self.assertAlmostEqual(sum(self.res.earn_prop), minted, places=6)

    def test_pplns_conserves_reward_exactly(self):
        minted = self.res.blocks * self.res.block_reward
        self.assertAlmostEqual(sum(self.res.earn_pplns), minted, places=6)

    def test_pps_pays_rate_times_shares(self):
        expected = self.res.total_shares * self.res.pps_rate
        self.assertAlmostEqual(sum(self.res.earn_pps), expected, places=6)

    def test_per_share_series_sum_matches_earnings(self):
        # The per-share payout arrays must sum to the per-miner earnings totals.
        self.assertAlmostEqual(sum(self.res.pay_prop), sum(self.res.earn_prop), places=6)
        self.assertAlmostEqual(sum(self.res.pay_pplns), sum(self.res.earn_pplns), places=6)
        self.assertAlmostEqual(sum(self.res.pay_pps), sum(self.res.earn_pps), places=6)


class TestFairness(unittest.TestCase):
    def test_earnings_track_hashpower_all_schemes(self):
        miners = [Miner("Ada", 50), Miner("Bo", 30), Miner("Cy", 15), Miner("Di", 5)]
        # Long run so the law of large numbers kicks in.
        res = run(miners, difficulty=600, reward=25.0, blocks=1500, seed=2026)
        tot_w = sum(m.hashpower for m in miners)
        for scheme in (res.earn_pps, res.earn_prop, res.earn_pplns):
            total = sum(scheme)
            for i, m in enumerate(miners):
                got = scheme[i] / total
                want = m.hashpower / tot_w
                # within 6% relative for every miner, every scheme
                self.assertAlmostEqual(got, want, delta=0.06 * want + 0.005,
                                       msg="miner %s scheme fairness off" % m.name)

    def test_mean_payout_per_share(self):
        # PPS pays a FIXED rate per share regardless of luck -> mean == rate exactly.
        # PROP/PPLNS only ever pay out what is minted, so their mean-per-share
        # equals rate * realized_luck (an exact identity). All three converge to
        # the same expected value as luck -> 1; they differ only in *variance*.
        miners = [Miner("A", 1), Miner("B", 1)]
        res = run(miners, difficulty=500, reward=50.0, blocks=4000, seed=99)
        rate = res.pps_rate

        mean_pps = sum(res.pay_pps) / len(res.pay_pps)
        mean_prop = sum(res.pay_prop) / len(res.pay_prop)
        mean_pplns = sum(res.pay_pplns) / len(res.pay_pplns)

        # PPS is exactly the rate, every share.
        self.assertAlmostEqual(mean_pps, rate, places=9)
        # Exact identity: PROP/PPLNS mean-per-share == minted / total_shares == rate * luck.
        self.assertAlmostEqual(mean_prop, rate * res.aggregate_luck, places=6)
        self.assertAlmostEqual(mean_pplns, rate * res.aggregate_luck, places=6)
        # Over a long run luck converges to ~1, so all three land near the rate.
        self.assertAlmostEqual(res.aggregate_luck, 1.0, delta=0.08)
        self.assertAlmostEqual(mean_prop, rate, delta=0.08 * rate)


class TestVariance(unittest.TestCase):
    def test_variance_ordering_pps_pplns_prop(self):
        miners = [Miner("A", 50), Miner("B", 50)]
        res = run(miners, difficulty=1000, reward=50.0, blocks=400,
                  pplns_n=2000, seed=2026)
        cv_pps = coeff_of_variation(res.pay_pps)
        cv_prop = coeff_of_variation(res.pay_prop)
        cv_pplns = coeff_of_variation(res.pay_pplns)
        # PPS is a constant series -> zero variance.
        self.assertAlmostEqual(cv_pps, 0.0, places=9)
        # The canonical result: PPLNS smooths, PROP is luck-exposed.
        self.assertLess(cv_pps, cv_pplns)
        self.assertLess(cv_pplns, cv_prop)

    def test_larger_pplns_window_lowers_variance(self):
        miners = [Miner("A", 1), Miner("B", 1)]
        small = run(miners, difficulty=800, blocks=400, pplns_n=800, seed=5)
        large = run(miners, difficulty=800, blocks=400, pplns_n=6400, seed=5)
        self.assertLess(coeff_of_variation(large.pay_pplns),
                        coeff_of_variation(small.pay_pplns))


class TestLuck(unittest.TestCase):
    def test_pps_pool_pl_identity(self):
        res = run([Miner("A", 1)], difficulty=500, reward=50.0, blocks=300, seed=3)
        minted = res.blocks * res.block_reward
        paid = res.total_shares * res.pps_rate
        self.assertAlmostEqual(res.pps_pool_pl, minted - paid, places=6)

    def test_aggregate_luck_matches_shares(self):
        res = run([Miner("A", 1)], difficulty=500, reward=50.0, blocks=300, seed=3)
        self.assertAlmostEqual(res.aggregate_luck,
                               (res.blocks * res.difficulty) / res.total_shares,
                               places=9)

    def test_lucky_pool_means_pps_profit(self):
        # Pool P/L sign must follow luck: luck > 1 (fewer shares than expected)
        # => pool paid out less than it minted => profit, and vice versa.
        res = run([Miner("A", 1)], difficulty=500, reward=50.0, blocks=500, seed=42)
        if res.aggregate_luck > 1.0:
            self.assertGreater(res.pps_pool_pl, 0.0)
        elif res.aggregate_luck < 1.0:
            self.assertLess(res.pps_pool_pl, 0.0)


class TestDeterminismAndEdges(unittest.TestCase):
    def test_same_seed_same_result(self):
        miners = [Miner("A", 2), Miner("B", 1)]
        r1 = run(miners, seed=123)
        r2 = run(miners, seed=123)
        self.assertEqual(r1.shares_per_miner, r2.shares_per_miner)
        self.assertEqual(r1.earn_prop, r2.earn_prop)
        self.assertEqual(r1.earn_pplns, r2.earn_pplns)

    def test_different_seed_different_shares(self):
        miners = [Miner("A", 1), Miner("B", 1)]
        r1 = run(miners, seed=1)
        r2 = run(miners, seed=2)
        self.assertNotEqual(r1.shares_per_miner, r2.shares_per_miner)

    def test_single_miner_takes_everything(self):
        res = run([Miner("Solo", 1)], difficulty=200, reward=50.0, blocks=50, seed=8)
        minted = res.blocks * res.block_reward
        self.assertAlmostEqual(res.earn_prop[0], minted, places=6)
        self.assertAlmostEqual(res.earn_pplns[0], minted, places=6)

    def test_hashpower_need_not_be_normalized(self):
        # Weights 7000 and 3000 behave like 0.7 / 0.3.
        res = run([Miner("A", 7000), Miner("B", 3000)],
                  difficulty=500, blocks=1500, seed=2026)
        total = sum(res.earn_prop)
        self.assertAlmostEqual(res.earn_prop[0] / total, 0.7, delta=0.05)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            PoolSimulator([], 100)
        with self.assertRaises(ValueError):
            PoolSimulator([Miner("A", 1)], 0)
        with self.assertRaises(ValueError):
            PoolSimulator([Miner("A", 0)], 100)   # zero total hashpower
        with self.assertRaises(ValueError):
            PoolSimulator([Miner("A", 1)], 100).run(0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

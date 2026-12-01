"""Focused S2 regression checks: run with unittest discovery from repo root."""
import asyncio
import os
import subprocess
import sys
import unittest

from lab.s2 import executors, policy, shard
from lab.s2.distdata import parcels
from lab.s2.sim import replay
from lab.s2.trace import trace


def combine(a, b):
    return a * 10 + b


class ExecutorTests(unittest.TestCase):
    def test_runners_preserve_multi_argument_results_and_order(self):
        tasks = [(i, i + 1) for i in range(7)]
        expected = [combine(*task) for task in tasks]
        for runner in (executors.run_sequential, executors.run_threads, executors.run_processes):
            with self.subTest(runner=runner.__name__):
                self.assertEqual(runner(combine, tasks, 2), expected)

    def test_async_bounds_concurrency_and_preserves_order(self):
        async def check():
            active, peak = 0, 0

            async def task(i):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                try:
                    await asyncio.sleep(0.005 * (5 - i))
                    return i
                finally:
                    active -= 1

            result = await executors.run_async(task, [(i,) for i in range(5)], 2)
            self.assertEqual(result, list(range(5)))
            self.assertEqual(peak, 2)
            self.assertEqual(active, 0)

        asyncio.run(check())

    def test_async_rejects_zero_workers(self):
        async def identity(x):
            return x
        with self.assertRaises(ValueError):
            asyncio.run(executors.run_async(identity, [(1,)], 0))


class ClusterTests(unittest.TestCase):
    def test_queue_counts_starting_workers_and_eventually_scales_down(self):
        memory = {}
        pending = policy.Obs(0, 40, 0, 1, 4, 0.1, 20, 8)
        self.assertEqual(policy.policy_queue(pending, memory), 5)
        quiet = policy.Obs(10, 0, 0, 5, 0, 0, 20, 8)
        self.assertEqual(policy.policy_queue(quiet, memory), 5)
        quiet.t = 25
        self.assertEqual(policy.policy_queue(quiet, memory), policy.MIN_WORKERS)

    def test_shard_is_stable_across_hash_seeds(self):
        code = "from lab.s2.shard import shard_of; print([shard_of(str(i), 7) for i in range(20)])"
        values = [subprocess.check_output([sys.executable, '-B', '-c', code],
                  env=os.environ | {'PYTHONHASHSEED': str(seed)}) for seed in (1, 987)]
        self.assertEqual(values[0], values[1])

    def test_shard_balances_skewed_depots(self):
        ids = parcels()
        for n in (1, 2, 4, 7):
            counts = [0] * n
            for parcel in ids:
                rank = shard.shard_of(shard.shard_key(parcel), n)
                self.assertTrue(0 <= rank < n)
                counts[rank] += 1
            self.assertEqual(sum(counts), len(ids))
            self.assertLessEqual(max(counts) / (len(ids) / n), 1.25)

    def test_queue_generalizes_to_other_traces_and_cold_starts(self):
        for seed in (21, 37, 58, 79):
            for cold in (0.1, 10, 25, 40):
                with self.subTest(seed=seed, cold=cold):
                    cpu = replay(policy.policy_cpu, seed, cold)
                    queue = replay(policy.policy_queue, seed, cold)
                    self.assertEqual(queue['served'], sum(trace(seed)))
                    self.assertLess(queue['cost'], cpu['cost'])
                    self.assertLessEqual(queue['p95_wait_s'], cpu['p95_wait_s'])
                    self.assertTrue(all(policy.MIN_WORKERS <= row['ready'] + row['starting']
                                        <= policy.MAX_WORKERS for row in queue['timeline']))


if __name__ == '__main__':
    unittest.main()

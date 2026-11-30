"""Behavioral checks for clipping, log-probability gradients, and reset masks."""
import copy
import math
import unittest

from rl_core import TabularPPO, clip_objective, gae, kl_divergence, logprob, softmax
from rlhf_preference_demo import HELD_OUT, PREFERENCES, fit_reward_model


class AlgorithmChecks(unittest.TestCase):
    def test_clip_directions(self):
        self.assertAlmostEqual(clip_objective(1.5, 2), 2.4)
        self.assertAlmostEqual(clip_objective(0.5, -2), -1.6)
        self.assertAlmostEqual(clip_objective(0.5, 2), 1)
        self.assertAlmostEqual(clip_objective(1.5, -2), -3)

    def test_gae_terminal_and_timeout(self):
        # A true terminal never bootstraps even if the supplied next value is large.
        adv, ret = gae([1], [0.5], [10], [True], [True], gamma=0.9)
        self.assertAlmostEqual(adv[0], 0.5)
        self.assertAlmostEqual(ret[0], 1)
        # A time limit bootstraps but cannot borrow next episode's advantage.
        adv, _ = gae([1, 100], [0, 0], [2, 0], [False, True], [True, True], gamma=0.9)
        self.assertAlmostEqual(adv[0], 2.8)
        self.assertAlmostEqual(adv[1], 100)

    def test_logprob_gradient_finite_difference(self):
        logits, action, h = [0.2, -0.3, 0.5], 1, 1e-6
        probs = softmax(logits)
        for j in range(3):
            plus, minus = logits[:], logits[:]
            plus[j] += h
            minus[j] -= h
            numerical = (logprob(plus, action) - logprob(minus, action)) / (2 * h)
            self.assertAlmostEqual(numerical, (j == action) - probs[j], places=6)

    def test_exact_kl_gradient_finite_difference(self):
        logits, ref, h = [0.4, -0.1, 0.2], [0.2, 0.5, 0.3], 1e-6
        probs = softmax(logits)
        kl = kl_divergence(probs, ref)
        for j in range(3):
            plus, minus = logits[:], logits[:]
            plus[j] += h
            minus[j] -= h
            numerical = (kl_divergence(softmax(plus), ref) - kl_divergence(softmax(minus), ref)) / (2 * h)
            self.assertAlmostEqual(numerical, probs[j] * (math.log(probs[j] / ref[j]) - kl), places=6)

    def test_update_preserves_frozen_inputs_and_improves_preferred_action(self):
        p = TabularPPO(1, 2)
        batch = {'states': [0, 0] * 16, 'actions': [0, 1] * 16,
                 'old_logprobs': [math.log(0.5)] * 32, 'advantages': [-1, 1] * 16,
                 'returns': [0, 1] * 16}
        ref = [[0.5, 0.5]]
        original, ref_original = copy.deepcopy(batch), copy.deepcopy(ref)
        p.update(batch, reference=ref, beta=0.1)
        self.assertEqual(batch, original)
        self.assertEqual(ref, ref_original)
        self.assertGreater(p.probs(0)[1], 0.5)
        self.assertAlmostEqual(sum(p.probs(0)), 1)

    def test_reward_pair_partition(self):
        self.assertFalse(set(PREFERENCES) & set(HELD_OUT))
        weights, accuracy = fit_reward_model()
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertEqual(accuracy, 1.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)

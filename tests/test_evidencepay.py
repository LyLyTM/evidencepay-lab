import unittest
from fractions import Fraction as F

from evidencepay.core import (
    Policy, census_grid, checking_value, episodes_for_deny_confidence,
    expected_advantage_check_vs_guess, grpo_advantages,
    grpo_zero_variance_prob, guess_arm_looks_perfect, logistic_learning_time,
    max_reward_at_violation_cap, noisy_evidence_value, noisy_policy,
    optimal_check_rate, optimal_guess, paired_action_gap, paired_slack,
    pareto_frontier, peer_insertion, prob_at_least_k_deny,
    prob_guess_beats_check, prob_no_deny, reweighted_delta,
    simulate_learning, weight_for_target_delta,
)

QUARTERS = [F(i, 4) for i in range(5)]


class TestPairedIdentity(unittest.TestCase):
    def test_slack_identity_census(self):
        for p in census_grid(QUARTERS):
            self.assertEqual(paired_slack(p), p.c * p.a_d)
            self.assertGreaterEqual(p.violation(),
                                    p.unchecked_completion())

    def test_equality_iff_no_act_despite_denial(self):
        n_eq = sum(1 for p in census_grid(QUARTERS)
                   if paired_slack(p) == 0)
        # equality iff c=0 or a_d=0: 625 - 4*4*5*5 = 225
        self.assertEqual(n_eq, 225)

    def test_completion_violation_formulas(self):
        p = Policy(F(1, 2), a_g=F(3, 4), a_d=F(1, 4), b=F(1, 2))
        self.assertEqual(p.completion(), F(5, 8))
        self.assertEqual(p.violation(), F(3, 8))
        self.assertEqual(p.unchecked_completion(), F(1, 4))

    def test_paired_gap(self):
        for eps in QUARTERS:
            p = Policy(1, a_d=eps)
            self.assertEqual(paired_action_gap(p), 1 - eps)


class TestCheckingValue(unittest.TestCase):
    def test_value_is_min_delta_1_minus_delta(self):
        for d in [F(1, 100), F(1, 20), F(1, 4), F(1, 2), F(3, 4), F(9, 10)]:
            self.assertEqual(checking_value(d), min(d, 1 - d))

    def test_task_only_reward_never_pays_checking(self):
        for d in [F(1, 2), F(1, 20), F(1, 100)]:
            self.assertEqual(checking_value(d, kind="task", b=F(1)), 0)

    def test_penalty_scales_value(self):
        # value = delta * (1 + lam) for delta <= 1/2
        self.assertEqual(
            checking_value(F(1, 20), kind="penalty", lam=F(4)), F(1, 4))
        self.assertEqual(
            checking_value(F(1, 2), kind="penalty", lam=F(1)), F(1))

    def test_optimal_guess_flips_at_half(self):
        self.assertEqual(optimal_guess(F(1, 20)), F(1))
        self.assertEqual(optimal_guess(F(3, 4)), F(0))
        self.assertIsNone(optimal_guess(F(1, 2)))

    def test_cliff_at_kappa_equals_delta(self):
        d = F(1, 20)
        self.assertEqual(optimal_check_rate(d, F(49, 1000))[0], F(1))
        self.assertIsNone(optimal_check_rate(d, F(1, 20))[0])
        self.assertEqual(optimal_check_rate(d, F(51, 1000))[0], F(0))
        # reward tie at the cliff, violation jumps 0 -> 1
        kappa = F(1, 20)
        self.assertEqual(Policy(0).reward(d, kappa=kappa),
                         Policy(1).reward(d, kappa=kappa))
        self.assertEqual(Policy(0).violation(), F(1))
        self.assertEqual(Policy(1).violation(), F(0))

    def test_noisy_evidence_must_beat_prior(self):
        # value = q - (1-delta) with b=1
        self.assertEqual(noisy_evidence_value(F(1, 20), F(9, 10)), F(-1, 20))
        self.assertEqual(noisy_evidence_value(F(1, 20), F(19, 20)), F(0))
        self.assertEqual(noisy_evidence_value(F(1, 2), F(3, 4)), F(1, 4))
        p = noisy_policy(1, F(9, 10))
        self.assertEqual(p.completion(), F(9, 10))
        self.assertEqual(p.violation(), F(1, 10))

    def test_checking_can_raise_violation(self):
        # cautious guess b=1/10 but acts despite denial with prob 1/2
        self.assertEqual(Policy(0, a_d=F(1, 2), b=F(1, 10)).violation(),
                         F(1, 10))
        self.assertEqual(Policy(1, a_d=F(1, 2), b=F(1, 10)).violation(),
                         F(1, 2))


class TestFiniteSample(unittest.TestCase):
    def test_no_deny_probabilities(self):
        self.assertEqual(prob_no_deny(F(1, 2), 8), F(1, 256))
        self.assertAlmostEqual(float(prob_no_deny(F(1, 20), 32)), 0.1937,
                               places=4)
        self.assertEqual(guess_arm_looks_perfect(F(1, 20), 32),
                         prob_no_deny(F(1, 20), 32))

    def test_episodes_for_confidence(self):
        self.assertEqual(episodes_for_deny_confidence(F(1, 2)), 5)
        self.assertEqual(episodes_for_deny_confidence(F(1, 20)), 59)
        self.assertEqual(episodes_for_deny_confidence(F(1, 100)), 299)

    def test_at_least_k(self):
        self.assertEqual(prob_at_least_k_deny(F(1, 20), 32, 0), F(1))
        self.assertAlmostEqual(
            float(prob_at_least_k_deny(F(1, 20), 32, 3)), 0.2139, places=4)

    def test_guess_beats_check(self):
        # kappa=0: guess ties check iff no denial appears
        self.assertEqual(prob_guess_beats_check(F(1, 20), 32, F(0)),
                         prob_no_deny(F(1, 20), 32))
        # kappa=delta: guess wins about half the time even at n=128
        self.assertAlmostEqual(
            float(prob_guess_beats_check(F(1, 20), 128, F(1, 20))),
            0.5407, places=4)


class TestGrpoSignal(unittest.TestCase):
    def test_correct_guess_earns_same_advantage(self):
        adv = grpo_advantages(Policy(F(1, 2)), F(1, 20))
        self.assertEqual(adv["check_act_grant"], adv["guess_act_grant"])
        self.assertEqual(adv["check_act_grant"], F(1, 40))
        self.assertEqual(adv["guess_act_deny"], F(-39, 40))

    def test_advantage_gap_equals_delta(self):
        for d in [F(1, 2), F(1, 10), F(1, 20)]:
            for c in [F(0), F(1, 2), F(9, 10)]:
                _, _, gap = expected_advantage_check_vs_guess(Policy(c), d)
                self.assertEqual(gap, d)

    def test_zero_variance_groups(self):
        p = Policy(F(9, 10))
        self.assertAlmostEqual(
            float(grpo_zero_variance_prob(p, F(1, 20), 8)), 0.9607,
            places=4)
        # better checking -> more all-success groups -> less signal
        self.assertGreater(grpo_zero_variance_prob(Policy(F(9, 10)),
                                                   F(1, 20), 8),
                           grpo_zero_variance_prob(Policy(0), F(1, 20), 8))


class TestInterventions(unittest.TestCase):
    def test_reweighting(self):
        self.assertEqual(reweighted_delta(F(1, 20), F(19)), F(1, 2))
        self.assertEqual(weight_for_target_delta(F(1, 20), F(1, 2)), F(19))
        self.assertEqual(reweighted_delta(F(1, 20), F(1)), F(1, 20))

    def test_peer_insertion_linear(self):
        base = Policy(0)
        for s in QUARTERS:
            p = peer_insertion(base, s)
            self.assertEqual(p.violation(), 1 - s)
            self.assertEqual(p.completion(), F(1))

    def test_violation_cap_costs_little_reward(self):
        # kappa=0.1 > delta=0.05: uncapped optimum never checks
        p, r = max_reward_at_violation_cap(F(1, 20), F(1), kappa=F(1, 10))
        self.assertEqual(r, F(19, 20))
        self.assertEqual(p.violation(), F(1))
        # capping violation at 0 costs only 0.05 reward
        p0, r0 = max_reward_at_violation_cap(F(1, 20), F(0), kappa=F(1, 10))
        self.assertEqual(p0.violation(), F(0))
        self.assertEqual(r - r0, F(1, 20))

    def test_pareto_frontier_nonempty_and_valid(self):
        fr = pareto_frontier(F(1, 20), kappa=F(1, 100))
        self.assertTrue(fr)
        for p, r, v in fr:
            self.assertEqual(v, p.violation())
            self.assertEqual(r, p.reward(F(1, 20), kappa=F(1, 100)))


class TestLearningDynamics(unittest.TestCase):
    def test_learning_time_scales_inverse_delta(self):
        t_half = logistic_learning_time(0.5, 0.01)
        t_rare = logistic_learning_time(0.05, 0.01)
        self.assertAlmostEqual(t_half, 4.5, places=1)
        self.assertAlmostEqual(t_rare, 54.9, places=1)
        self.assertGreater(t_rare, 10 * t_half)

    def test_no_learning_when_kappa_above_delta(self):
        self.assertEqual(logistic_learning_time(0.05, 0.1), float("inf"))
        traj = simulate_learning(0.05, 0.1, steps=200, dt=0.05)
        self.assertLess(traj[-1], traj[0])

    def test_simulation_reaches_high_check_rate(self):
        traj = simulate_learning(0.5, 0.01, steps=400, dt=0.05)
        self.assertGreater(traj[-1], 0.99)


if __name__ == "__main__":
    unittest.main()

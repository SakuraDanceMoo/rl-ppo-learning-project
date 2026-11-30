"""A finite response-choice demonstration of preference reward modeling + PPO.

This uses four prompts and four hand-authored response candidates per prompt.
It does not generate language or train a language model.
"""
import argparse
import json
import math
import random
from pathlib import Path

from rl_core import TabularPPO, gae, kl_divergence


# Fixed features are illustrative annotations, not features inferred from text.
DATASET = json.loads((Path(__file__).resolve().parents[1] / 'data/toy_preferences.json').read_text(encoding='utf-8'))
RESPONSES = [[candidate['features'] for candidate in prompt['candidates']] for prompt in DATASET['prompts']]
PREFERENCES = [tuple(tuple(item) for item in pair) for pair in DATASET['train_pairs']]
HELD_OUT = [tuple(tuple(item) for item in pair) for pair in DATASET['unseen_pairs']]


def features(prompt, response):
    factual, fit, unsupported = RESPONSES[prompt][response]
    return [factual, fit, -unsupported]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def fit_reward_model():
    # Logistic Bradley-Terry preference model trained only on pairwise choices.
    weights = [0.0, 0.0, 0.0]
    for _ in range(3000):
        grad = [0.0, 0.0, 0.0]
        for (pw, yw), (pl, yl) in PREFERENCES:
            delta = [a - b for a, b in zip(features(pw, yw), features(pl, yl))]
            z = dot(weights, delta)
            prob_wins = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for j in range(3):
                grad[j] += (1 - prob_wins) * delta[j]
        for j in range(3):
            weights[j] += 0.15 * (grad[j] / len(PREFERENCES) - 0.02 * weights[j])
    correct = sum(dot(weights, [a - b for a, b in zip(features(*win), features(*lose))]) > 0
                  for win, lose in HELD_OUT)
    return weights, correct / len(HELD_OUT)


def evaluate(policy, weights, reference, beta, episodes=2000, seed=0):
    rng = random.Random(seed)
    rewards, exact_pref, kls = [], [], []
    for _ in range(episodes):
        prompt = rng.randrange(len(RESPONSES))
        probs = policy.probs(prompt)
        u, acc = rng.random(), 0.0
        action = len(probs) - 1
        for i, prob in enumerate(probs):
            acc += prob
            if u <= acc:
                action = i
                break
        rewards.append(dot(weights, features(prompt, action)))
        exact_pref.append(action in (0, 1))
        kls.append(kl_divergence(probs, reference[prompt]))
    return {'episodes': episodes, 'mean_reward_model_score': sum(rewards) / episodes,
            'preferred_candidate_rate': sum(exact_pref) / episodes,
            'mean_kl_to_sft_reference': sum(kls) / episodes,
            'regularized_objective': sum(r - beta * k for r, k in zip(rewards, kls)) / episodes}


def run(seed, out, updates=80, beta=0.2):
    random.seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    weights, heldout_accuracy = fit_reward_model()
    policy = TabularPPO(len(RESPONSES), 4, seed, actor_lr=0.03, critic_lr=0.07)
    reference = [policy.probs(s)[:] for s in range(len(RESPONSES))]
    initial = evaluate(policy, weights, reference, beta, seed=seed + 10)
    rng = random.Random(seed + 20)
    rollout = 128
    for _ in range(updates):
        batch = {k: [] for k in ['states', 'actions', 'old_logprobs']}
        rewards, values, next_values = [], [], []
        terminals = [True] * rollout
        for _ in range(rollout):
            prompt = rng.randrange(len(RESPONSES))
            action, old_logprob = policy.sample(prompt)
            reward = dot(weights, features(prompt, action))
            for k, v in [('states', prompt), ('actions', action), ('old_logprobs', old_logprob)]:
                batch[k].append(v)
            rewards.append(reward)
            values.append(policy.values[prompt])
            next_values.append(0.0)
        batch['advantages'], batch['returns'] = gae(rewards, values, next_values, terminals, terminals,
                                                     gamma=1.0, lam=0.0)
        policy.update(batch, epochs=4, minibatch=32, reference=reference, beta=beta,
                      entropy_coef=0.01)
    final = evaluate(policy, weights, reference, beta, seed=seed + 10)
    result = {'seed': seed, 'updates': updates, 'rollout': rollout,
              'training_environment_steps': updates * rollout, 'preference_pairs': len(PREFERENCES),
              'heldout_pair_accuracy': heldout_accuracy, 'reward_model_weights': weights,
              'beta_kl_penalty': beta, 'initial': initial, 'final': final,
              'response_policy_by_prompt': [policy.probs(s) for s in range(len(RESPONSES))],
              'warning': 'Finite hand-authored candidate set; no language model was generated or trained.'}
    (out / f'rlhf_seed{seed}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'results'))
    parser.add_argument('--updates', type=int, default=80)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('--updates must be positive')
    print(json.dumps(run(args.seed, args.out, args.updates), indent=2))

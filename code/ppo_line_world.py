"""Runnable PPO on a seven-position stochastic corridor."""
import argparse
import csv
import json
import random
from pathlib import Path

from rl_core import TabularPPO, categorical, gae


class LineWorld:
    """Start at 3, left terminal=0, right terminal=6; 10% action reversal."""
    def __init__(self, seed=0, slip=0.1, max_steps=24):
        self.rng = random.Random(seed)
        self.slip, self.max_steps = slip, max_steps
        self.reset()

    def reset(self):
        self.state, self.steps = 3, 0
        return self.state

    def step(self, action):
        if self.rng.random() < self.slip:
            action = 1 - action
        self.state += 1 if action else -1
        self.steps += 1
        terminated = self.state in (0, 6)
        truncated = not terminated and self.steps >= self.max_steps
        reward = (1.0 if self.state == 6 else -1.0 if self.state == 0 else 0.0) - 0.01
        return self.state, reward, terminated, truncated


def evaluate(policy, seed, episodes=200):
    env, rng = LineWorld(seed), random.Random(seed + 100000)
    returns, wins = [], 0
    for _ in range(episodes):
        s, total = env.reset(), 0.0
        while True:
            a = categorical(policy.probs(s), rng)
            s, reward, term, trunc = env.step(a)
            total += reward
            if term or trunc:
                wins += s == 6
                returns.append(total)
                break
    return {'mean_return': sum(returns) / episodes, 'success_rate': wins / episodes,
            'episodes': episodes, 'eval_seed': seed}


def run(seed, out, updates=60, rollout=128, eval_episodes=200):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env, policy = LineWorld(seed + 1), TabularPPO(7, 2, seed)
    baseline = evaluate(policy, 1000 + seed, eval_episodes)
    s, records = env.reset(), []
    for update in range(updates + 1):
        score = evaluate(policy, 1000 + seed, eval_episodes)
        row = {'update': update, 'environment_steps': update * rollout,
               **score, 'clip_fraction': 0.0}
        if update == updates:
            records.append(row)
            break
        batch = {k: [] for k in ['states', 'actions', 'old_logprobs']}
        rewards, values, next_values, terms, ends = [], [], [], [], []
        for _ in range(rollout):
            a, old = policy.sample(s)
            nxt, r, term, trunc = env.step(a)
            for key, value in [('states', s), ('actions', a), ('old_logprobs', old)]:
                batch[key].append(value)
            rewards.append(r)
            values.append(policy.values[s])
            next_values.append(policy.values[nxt])
            terms.append(term)
            ends.append(term or trunc)
            s = env.reset() if term or trunc else nxt
        batch['advantages'], batch['returns'] = gae(rewards, values, next_values, terms, ends)
        row['clip_fraction'] = policy.update(batch)['clip_fraction']
        records.append(row)
    with (out / f'lineworld_seed{seed}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = {'seed': seed, 'updates': updates, 'rollout': rollout,
              'training_environment_steps': updates * rollout, 'initial': baseline,
              'final': score, 'right_probability_by_state': [policy.probs(i)[1] for i in range(7)],
              'conditions': {'positions': 7, 'start': 3, 'slip': 0.1, 'timeout': 24,
                             'step_cost': 0.01, 'gamma': 0.99, 'gae_lambda': 0.95,
                             'epsilon': 0.2, 'epochs': 4, 'minibatch': 32,
                             'actor_lr': 0.04, 'critic_lr': 0.08, 'entropy_coef': 0.01}}
    (out / f'lineworld_seed{seed}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (out / f'lineworld_policy_seed{seed}.json').write_text(json.dumps({'logits': policy.logits, 'values': policy.values}), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parents[1] / 'results'))
    parser.add_argument('--updates', type=int, default=60)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('--updates must be positive')
    print(json.dumps(run(args.seed, args.out, args.updates), indent=2))

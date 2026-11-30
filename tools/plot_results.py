"""Render real recorded metrics. Optional dependency: matplotlib>=3.8."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    root = args.root
    summary = json.loads((root / 'results/summary.json').read_text(encoding='utf-8'))
    out = args.output_dir if args.output_dir is not None else root / 'docs/assets'
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for run in summary['lineworld']:
        with (root / f'results/lineworld_seed{run["seed"]}.csv').open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        steps = [int(x['environment_steps']) for x in rows]
        axes[0].plot(steps, [float(x['success_rate']) for x in rows], label=f'Seed {run["seed"]}')
        axes[1].plot(steps, [float(x['mean_return']) for x in rows], label=f'Seed {run["seed"]}')
    axes[0].set(title='PPO in stochastic LineWorld', ylabel='Success rate (200 evaluation episodes)', ylim=(0, 1.05))
    axes[1].set(title='Return on independent evaluation episodes', ylabel='Mean episode return')
    for ax in axes:
        ax.set_xlabel('Training environment steps')
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.savefig(out / 'ppo_learning_curve.png', dpi=170)
    plt.close(fig)
    rlhf = summary['rlhf']
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    axes[0].bar(['Initial', 'After PPO'], [rlhf[x]['preferred_candidate_rate'] for x in ['initial', 'final']], color=['#8899aa', '#087f8c'])
    axes[0].set(title='Finite response-choice demonstration', ylabel='Preferred candidate rate (2,000 samples)', ylim=(0, 1.08))
    axes[1].bar(['Initial', 'After PPO'], [rlhf[x]['mean_kl_to_sft_reference'] for x in ['initial', 'final']], color=['#8899aa', '#d56a2d'])
    axes[1].set(title='KL penalty is not a hard distance bound', ylabel='Mean exact KL to fixed reference (nats)')
    fig.savefig(out / 'rlhf_comparison.png', dpi=170)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()

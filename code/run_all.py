"""Run the small reproducible experiments; no third-party dependencies."""
import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ppo_line_world import run as run_lineworld
from rlhf_preference_demo import run as run_rlhf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'results')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    start = time.perf_counter()
    lines = []
    for seed in args.seeds:
        result = run_lineworld(seed, args.out)
        lines.append(result)
        print(f'LineWorld seed={seed}: {result["initial"]["success_rate"]:.3f} -> {result["final"]["success_rate"]:.3f}')
    rlhf = run_rlhf(7, args.out)
    try:
        now = datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat()
    except ZoneInfoNotFoundError:
        from datetime import timedelta, timezone
        now = datetime.now(timezone(timedelta(hours=8))).isoformat()
    summary = {'completed_at': now, 'python': sys.version, 'platform': platform.platform(),
               'processor': platform.processor(), 'elapsed_seconds': time.perf_counter() - start,
               'third_party_dependencies': [], 'lineworld': lines, 'rlhf': rlhf,
               'aggregate': {
                   'seeds': args.seeds,
                   'initial_success_mean': statistics.mean(x['initial']['success_rate'] for x in lines),
                   'final_success_mean': statistics.mean(x['final']['success_rate'] for x in lines),
                   'final_success_population_std': statistics.pstdev(x['final']['success_rate'] for x in lines),
                   'initial_return_mean': statistics.mean(x['initial']['mean_return'] for x in lines),
                   'final_return_mean': statistics.mean(x['final']['mean_return'] for x in lines)}}
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'rlhf_initial': rlhf['initial'], 'rlhf_final': rlhf['final'],
                      'aggregate': summary['aggregate'], 'elapsed_seconds': summary['elapsed_seconds']}, indent=2))


if __name__ == '__main__':
    main()

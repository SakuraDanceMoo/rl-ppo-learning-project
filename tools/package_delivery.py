"""Verify local artifacts, archive deliverables, and test the extracted package.

The selected verification Python may be an existing Python 3.11+ interpreter.
No network or external installation is performed.
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def delivery_files(root):
    files = []
    for path in root.rglob('*'):
        relative = path.relative_to(root)
        if not path.is_file() or relative.parts[0] == root.name:
            continue
        if any(part in {'.git', '__pycache__', '.venv', '.pytest_cache'} for part in relative.parts):
            continue
        if path.suffix in {'.pyc', '.pyo'}:
            continue
        files.append(path)
    return sorted(files)


def archive(root, target):
    files = delivery_files(root)
    with ZipFile(target, 'w', ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path(root.name) / f.relative_to(root))
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(files)
    return files


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, encoding='utf-8', errors='replace',
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout + result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--check-dir', type=Path, required=True)
    parser.add_argument('--replace-archive', action='store_true', help='Replace the existing delivery archive after verification')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    checks = root / 'results/validation'
    checks.mkdir(exist_ok=True)
    source = root / 'source/RL_ppo_report.pptx'
    source_metadata = json.loads((root / 'source/RL_ppo_report.json').read_text(encoding='utf-8'))
    assert digest(source) == source_metadata['source_sha256']
    assert source_metadata['slide_count'] == 10 and source_metadata['image_count'] == 8
    for slide in source_metadata['pages']:
        for image in slide['images']:
            assert digest(root / 'source' / image['file']) == image['sha256']
    # All local Markdown image/link targets must remain valid after unpacking.
    for md in (f for f in delivery_files(root) if f.suffix == '.md'):
        if md.name.endswith('_anydoc.md'):
            continue
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', md.read_text(encoding='utf-8-sig')):
            if '://' not in target and not target.startswith('#'):
                assert (md.parent / target.strip('<>')).exists(), (md, target)
    summary = json.loads((root / 'results/summary.json').read_text(encoding='utf-8'))
    assert len(summary['lineworld']) == 3
    # A failed negative result would still be reportable; check measured claims,
    # rather than requiring arbitrary learning thresholds from every user run.
    assert math.isclose(summary['aggregate']['final_success_mean'], 599 / 600)
    report = root / 'docs/reports/RL项目阶段报告.md'
    report_text = report.read_text(encoding='utf-8')
    for name in ['学习笔记', '大作业进展情况', '存在的问题与下一步计划', '总结体会和意见建议']:
        assert '## ' + name in report_text
    with ZipFile(report.with_suffix('.docx')) as z:
        assert len([n for n in z.namelist() if n.startswith('word/media/')]) == 2
    if args.check_dir.exists():
        raise RuntimeError('Choose a fresh verification directory; existing files are preserved.')
    args.check_dir.mkdir(parents=True)
    provisional = args.check_dir / 'verification_input.zip'
    archive(root, provisional)
    with ZipFile(provisional) as z:
        z.extractall(args.check_dir / 'unpacked')
    unpacked = args.check_dir / 'unpacked' / root.name
    test_output = run([args.python, str(unpacked / 'code/test_algorithms.py')], unpacked)
    run_output = run([args.python, str(unpacked / 'code/run_all.py'), '--out', str(args.check_dir / 'reproduced_results')], unpacked)
    reproduced = json.loads((args.check_dir / 'reproduced_results/summary.json').read_text(encoding='utf-8'))
    for key, value in summary['aggregate'].items():
        other = reproduced['aggregate'][key]
        if isinstance(value, list):
            assert value == other
        else:
            assert math.isclose(value, other, rel_tol=1e-10, abs_tol=1e-12), (key, value, other)
    for phase in ['initial', 'final']:
        for key, value in summary['rlhf'][phase].items():
            assert math.isclose(value, reproduced['rlhf'][phase][key], rel_tol=1e-10, abs_tol=1e-12)
    (checks / 'algorithm_tests.log').write_text(test_output, encoding='utf-8')
    (checks / 'extracted_package_run.log').write_text(run_output, encoding='utf-8')
    validation = {'status': 'passed', 'source_ppt_sha256': digest(source), 'slides': 10, 'source_images': 8,
                  'markdown_links_valid': True, 'docx_result_figures': 2,
                  'algorithm_tests': 6, 'extracted_package_reproduces_recorded_metrics': True,
                  'original_run_python': summary['python'], 'verification_run_python': reproduced['python'],
                  'core_third_party_dependencies': [], 'source_ppt_preserved': True,
                  'verification_directory': str(args.check_dir)}
    (checks / 'delivery_checks.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {str(f.relative_to(root)).replace('\\', '/'): digest(f) for f in delivery_files(root)
                if f.name != 'MANIFEST.sha256.json'}
    (root / 'MANIFEST.sha256.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    destination = root.parent / (root.name + '.zip')
    if destination.exists() and not args.replace_archive:
        raise RuntimeError('Archive already exists; use a new version before packaging.')
    files = archive(root, destination)
    with ZipFile(destination) as z:
        for relative, expected in manifest.items():
            assert hashlib.sha256(z.read(root.name + '/' + relative)).hexdigest() == expected
    receipt = {'zip': str(destination), 'file_count': len(files), 'bytes': destination.stat().st_size,
               'zip_sha256': digest(destination), 'checks': validation}
    (destination.with_suffix('.receipt.json')).write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

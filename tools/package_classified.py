"""Build the user-requested PPT / documents / runnable-code ZIP distribution.

Requires python-docx only for rebuilding the relocated report. Core experiments
in the resulting code directory still use only the standard library.
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def copytree(source, target):
    excluded = {'__pycache__', '.git', 'reproduced'}
    if source.name == 'source':
        excluded.add('RL_ppo_report.pptx')
    shutil.copytree(source, target, ignore=lambda _, names: set(names) & excluded)


def main():
    root = Path(__file__).resolve().parents[1]
    target = root.parent / 'RL_PPO_分类交付_20261130'
    if target.exists():
        raise RuntimeError('Distribution already exists; preserve it and choose a new version.')
    slides, docs, code = [target / x for x in ['01_PPT', '02_文档', '03_代码']]
    for folder in [slides, docs, code]:
        folder.mkdir(parents=True)
    shutil.copy2(root / 'source/RL_ppo_report.pptx', slides / 'RL_ppo_report.pptx')
    conversion = docs / 'PPT转Markdown'
    copytree(root / 'source', conversion)
    copytree(root / 'docs/assets', docs / '图表')
    shutil.copy2(root / 'docs/IMPLEMENTATION.md', docs / '实现说明.md')
    reports = docs / '项目报告'
    reports.mkdir()
    text = (root / 'docs/reports/RL项目阶段报告.md').read_text(encoding='utf-8')
    text = text.replace('../assets/', '../图表/').replace('../../source/RL_ppo_report.pptx', '../../01_PPT/RL_ppo_report.pptx').replace('../../results/', '../../03_代码/results/')
    report = reports / 'RL项目阶段报告.md'
    report.write_text(text, encoding='utf-8')
    subprocess.run([sys.executable, str(root / 'tools/export_report_docx.py'), '--source', str(report)], check=True)
    text = (root / 'docs/experiments/2026-11-30.md').read_text(encoding='utf-8')
    text = text.replace('../assets/', '图表/').replace('../../data/', '../03_代码/data/').replace('../../results/', '../03_代码/results/').replace('../../source/RL_ppo_report.json', 'PPT转Markdown/RL_ppo_report.json').replace('../../MANIFEST.sha256.json', '../SHA256清单.json')
    (docs / '实验记录.md').write_text(text, encoding='utf-8')
    for folder in ['code', 'data', 'results']:
        copytree(root / folder, code / folder)
    for name in ['run.ps1', 'pyproject.toml']:
        shutil.copy2(root / name, code / name)
    (code / 'tools').mkdir()
    shutil.copy2(root / 'tools/plot_results.py', code / 'tools/plot_results.py')
    (code / 'requirements-optional.txt').write_text('matplotlib>=3.8,<4\n', encoding='utf-8')
    (code / 'README.md').write_text('''# 可运行代码

Python 3.11及以上即可运行，核心实验没有第三方依赖，也不下载模型。

在本目录打开终端。

```powershell
python code/test_algorithms.py
python code/run_all.py --out results/reproduced
```

也可使用 `powershell -ExecutionPolicy Bypass -File run.ps1`。
实测结果保留在results，重新运行写入results/reproduced。

若要重绘图，先安装requirements-optional.txt，然后运行。

```powershell
python tools/plot_results.py --output-dir ../02_文档/图表
```

详细方法见[实现说明](../02_文档/实现说明.md)，条件及结果见[实验记录](../02_文档/实验记录.md)。
代码包括表格策略PPO与有限候选回答RLHF教学示例，不包含真实大模型训练或DPO/GRPO实现。
''', encoding='utf-8')
    (target / 'README.md').write_text('''# RL与PPO分类交付包

| 目录 | 内容 |
| --- | --- |
| 01_PPT | 原始汇报PPT |
| 02_文档 | Word与Markdown阶段报告、PPT转稿及原图、实现说明、实验记录和实测图表 |
| 03_代码 | 可独立运行的代码、教学数据、原始实测记录及运行说明 |

[打开PPT](01_PPT/RL_ppo_report.pptx) · [Word报告](02_文档/项目报告/RL项目阶段报告.docx) · [代码运行说明](03_代码/README.md)

仓库地址为 https://github.com/SakuraDanceMoo/rl-ppo-learning-project ，可见性为公开。
SHA256清单用于核对包内文件，代码与数据的性质和实验条件见文档。
''', encoding='utf-8')
    # Verify that every relocated Markdown image and local link resolves.
    for path in target.rglob('*.md'):
        if path.name.endswith('_anydoc.md'):
            continue
        for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', path.read_text(encoding='utf-8-sig')):
            if '://' not in link and not link.startswith('#') and 'SHA256清单' not in link:
                assert (path.parent / link.strip('<>')).exists(), (path, link)
    manifest = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(target.rglob('*')) if p.is_file()}
    (target / 'SHA256清单.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    zip_path = target.with_suffix('.zip')
    if zip_path.exists():
        raise RuntimeError('ZIP already exists; preserve it and use a new version.')
    with ZipFile(zip_path, 'w', ZIP_DEFLATED) as z:
        for path in sorted(target.rglob('*')):
            if path.is_file():
                assert 'AI_USE' not in path.name
                z.write(path, Path(target.name) / path.relative_to(target))
    with ZipFile(zip_path) as z:
        assert z.testzip() is None
        for path, expected in manifest.items():
            assert hashlib.sha256(z.read(target.name + '/' + path)).hexdigest() == expected
    print(json.dumps({'zip':str(zip_path), 'bytes':zip_path.stat().st_size,
                      'files':len(manifest)+1,'categories':['01_PPT','02_文档','03_代码'],
                      'all_local_document_links_valid':True,'AI_USE_absent':True}, ensure_ascii=False))


if __name__ == '__main__':
    main()

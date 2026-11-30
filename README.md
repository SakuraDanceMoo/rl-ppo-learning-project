# RL与PPO学习项目

本项目以用户提供的 `RL_ppo_report.pptx` 为材料，先转换Markdown，再补充可运行教学代码与实测记录。核心代码仅用Python标准库，Python 3.11及以上即可运行，不需要GPU、API密钥或下载大模型。

## 快速运行

在本文件所在目录打开终端。

```powershell
python code/test_algorithms.py
python code/run_all.py --out results/reproduced
```

也可以运行项目脚本。

```powershell
powershell -ExecutionPolicy Bypass -File run.ps1
```

这会执行6项算法检查，运行3个随机种子的LineWorld PPO实验，以及1个有限候选回答的RLHF示例。新的结果写入 `results/reproduced/`，交付时的结果保留在 `results/`。

## 阅读顺序

1. [转换后的PPT Markdown](source/RL_ppo_report.md)，含10页文字、8张原图和讲稿。
2. [项目报告](docs/reports/RL项目阶段报告.md)，按四个栏目记录本次实际完成的工作。
3. [实现说明](docs/IMPLEMENTATION.md)，解释算法、代码边界和PPT概念勘误。
4. [实测摘要](results/summary.json)，记录参数、评估条件和运行环境。

## 项目内容

| 路径 | 内容 |
| --- | --- |
| source/RL_ppo_report.pptx | 输入PPT的原字节副本 |
| source/RL_ppo_report_anydoc.md | anydoc首次转换结果，保留原始输出 |
| source/RL_ppo_report.md / .json | 按实际页序整理的转换稿及核验信息 |
| source/assets/ | 从PPT直接提取的8张图片 |
| code/rl_core.py | 表格Actor/Critic、GAE、PPO-Clip与精确分类KL梯度 |
| code/ppo_line_world.py | 七位置随机走廊环境及PPO训练 |
| code/rlhf_preference_demo.py | 成对偏好奖励模型与候选回答策略优化 |
| code/test_algorithms.py | 6项数学与状态处理检查 |
| data/toy_preferences.json | AI编写的教学提示、候选回答与示例偏好 |
| results/ | 真实运行的CSV、JSON、策略参数和日志 |
| docs/assets/ | 从CSV和JSON实测数据绘制的图 |
| tools/ | 本地PPT提取、绘图与文档导出工具 |

## 单独运行

```powershell
python code/ppo_line_world.py --seed 0 --updates 60 --out results/lineworld_new
python code/rlhf_preference_demo.py --seed 7 --updates 80 --out results/rlhf_new
python tools/extract_pptx.py source/RL_ppo_report.pptx -o source/reconverted.md
```

核心实验无第三方依赖。仅重绘图表和重新导出Word时需要可选依赖。

```powershell
python -m pip install -r requirements-optional.txt
python tools/plot_results.py
python tools/export_report_docx.py
```

`results/summary.json` 对应交付时记录的实验。绘图工具默认读取该文件；用新运行数据绘图时，将 `--root` 指向按相同结构整理的独立结果根目录。

## 适用范围

LineWorld使用表格参数和解析梯度实现PPO，展示算法数据流。RLHF示例只在4个提示、每题4个预设回答中选择，候选特征和偏好标签为教学构造；奖励模型没有读取真实文本语义。它们能检查更新方向和反馈过程，不能作为大模型能力提升、真实幻觉消除或跨任务泛化的证据。DPO和GRPO沿用PPT的展望定位，本次代码未实现两种训练算法。

实验阶段、指标和复现依据见 [实验记录](docs/experiments/2026-11-30.md)。

## GitHub与分类交付

公开仓库为 https://github.com/SakuraDanceMoo/rl-ppo-learning-project 。
[发布核验回执](logs/github_publication.json)记录所核验的内容提交与二进制哈希。
[分类打包工具](tools/package_classified.py)将交付划分为PPT、文档和代码三个目录，
并调整相对文档链接；[解压验证记录](logs/classified_zip_validation.json)保存代码重跑与哈希核验结果。

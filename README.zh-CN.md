<p align="center">
  <a href="https://context0ps.github.io/threadline-site/">
    <img src="docs/assets/brand/readme-banner.png" alt="Threadline：告别 token 税。面向 AI 智能体的本地、可版本化记忆" width="100%">
  </a>
</p>

[English](README.md) | [简体中文](README.zh-CN.md) | [Website](https://context0ps.github.io/threadline-site/)

> 欢迎母语为中文的贡献者改进这份译文。发现问题请开 issue 或 PR，说明对应的英文段落即可。命令、参数、数字和 `prompt_hash` 请保持与英文版一致。

[![CI](https://github.com/Context0ps/threadline/actions/workflows/ci.yml/badge.svg)](https://github.com/Context0ps/threadline/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

智能体容易遗忘；为了“记住”而重放整段对话，会把 token 账单迅速抬高。
**Threadline 为 AI 智能体提供本地、可版本化的记忆，用少量精选事实作答，而不是整段历史。在 LongMemEval-S 上，它与完整历史只差一题，同时向作答模型发送的输入 token 减少约 97%。**

<sub>作答模型输入减少 97.15%；若计入事实选择调用则为 82.23%。构建记忆是单独成本——详见 [结果](docs/results.md)。</sub>

<!-- DEMO VIDEO: embed the recorded demo here. -->

![Threadline quickstart demo](docs/demo/quickstart.gif)

<sub>无模型快速上手：init → remember → recall → update → recall → inspect。可用 `vhs docs/demo/quickstart.tape` 重新录制。</sub>

## 为什么选 Threadline

- 📌 **每轮更短的提示。** 作答模型读的是精选事实，而不是整段记录——LongMemEval-S holdout 上作答输入减少 97.15%（含选择为 82.23%）。
- 🗂️ **带来源的类型化事实。** 主语、谓词、值、置信度与来源；模型抽取时还带简短证据摘录。
- 🔄 **更新保留历史。** `update` 替换当前生效值，旧值不删除，仍可被召回。
- ⏱️ **时间感知检索。** 基准流水线使用时间窗口提示与线索扩展，定位相关会话。
- 📏 **可度量、可复现的评估。** 报告记录模型、配置、用量与 `prompt_hash`，便于对比。

## 快速开始（约 60 秒）

需要 Python 3.10+。以下命令不调用模型：

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e .

threadline --data-dir .threadline init customer-42
threadline --data-dir .threadline remember customer-42 "customer-42" preference "email updates" --source support-turn-1
threadline --data-dir .threadline recall customer-42 "How should customer 42 be contacted?"

threadline --data-dir .threadline remember customer-42 "customer-42" preference "phone updates" --operation update --source support-turn-2
threadline --data-dir .threadline recall customer-42 "How should customer 42 be contacted?"
threadline --data-dir .threadline inspect customer-42
```

最后一次 recall 返回 `phone updates`，并链接到被替换的事实。默认 `--operation assert` 会让同一主语与谓词下的不同值同时保持生效。

## 结果

| 基准 | 完整历史 | Threadline | 作答模型输入 |
|---|---|---|---|
| LongMemEval-S（70 题 holdout） | 61/70 (87.1%) | 60/70 (85.7%) | 减少 97.15% |
| LoCoMo（200 题，类别 1–4） | 132/200 (66%) | 112/200 (56%) | 减少 95.4% |

单次运行、模型评判；输入列不含摄入成本。完整数字与限制说明见 [docs/results.md](docs/results.md)。

## 与智能体一起用

将 `threadline-mcp` 添加为 stdio MCP 服务器（数据目录为 `THREADLINE_DATA_DIR`，默认 `.threadline`）。工具：`threadline_create_session`、`threadline_get_context`、`threadline_commit_state`、`threadline_remember`、`threadline_recall`、`threadline_audit`。Codex 插件在 [`plugins/threadline/`](plugins/threadline/)。MCP 与 `threadline recall` 使用本地混合检索，不调用模型。

## 文档

- [结果](docs/results.md) · [复现基准](docs/reproduce.md) · [配置](docs/configuration.md)
- [架构](docs/architecture.md) · [实验与本地模型](docs/experiments.md) · [评估协议](docs/evaluation-protocol.md)
- [基准目录](benchmarks/README.md) · [预发布审计](docs/pre-release-audit.md)

## 路线图

- 在全部 500 道 LongMemEval-S 题目上评估。
- 缩小 LoCoMo 在列表、日期与多事实问题上的差距。
- 通过库与 MCP 暴露基准流水线。
- Rust 记忆引擎（先影子模式）：[docs/roadmap-rust-v2.md](docs/roadmap-rust-v2.md)。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。运行 `python -m unittest discover -s tests -p 'test_*.py'`。

## 许可证

采用 [Apache License, Version 2.0](LICENSE)。见 [NOTICE](NOTICE)。

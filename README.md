# hello-ai

一个 AI 实验项目。

## 目录结构

```
hello-ai/
├── src/          # 源代码
├── data/
│   ├── raw/      # 原始数据（不提交到 git）
│   └── processed/ # 清洗/处理后的数据（不提交到 git）
├── models/       # 训练好的模型文件（不提交到 git）
├── notebooks/    # Jupyter 实验笔记本
├── tests/        # 单元测试
├── configs/      # 配置文件
└── docs/         # 项目文档
```

## 快速开始

```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

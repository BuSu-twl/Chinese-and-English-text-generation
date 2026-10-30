# 中英文文本生成项目（Chinese-and-English-text-generation）

> 基于多层 LSTM 的中英文文本生成模型 · 课程实训项目

![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-orange.svg)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-blue.svg)

在复现英文莎士比亚风格文本生成的基础上拓展中文生成功能，构建中英文双语言训练与生成模型。

## ✨ 特性

- **多层 LSTM 生成**：基于 TensorFlow 搭建多层 LSTM 文本生成模型。
- **中文边界处理**：采用 `jieba` 分词解决中文词汇边界问题，并构建中文字符级词汇表。
- **中英文双语言**：同一框架支持中英文训练与生成。
- **可视化交互**：`Tkinter` 图形界面支持模型训练与生成过程可视化。
- **训练优化**：`RMSProp` 优化器辅以梯度裁剪解决梯度问题，纯 CPU 环境完成训练。

## 🛠 技术栈

`TensorFlow` · `LSTM` · `jieba` · `Tkinter` · `RMSProp` + 梯度裁剪

## 🚀 快速开始

```bash
pip install -r requirements.txt
python train.py          # 训练模型（中/英可配置）
python generate.py       # 生成文本
python gui.py             # 启动 Tkinter 可视化界面
```

## 📁 项目结构（建议）

```
Chinese-and-English-text-generation/
├─ model/                # LSTM 模型定义
├─ data/                 # 中英文语料
├─ train.py              # 训练脚本
├─ generate.py           # 生成脚本
├─ gui.py                # Tkinter 界面
├─ requirements.txt
└─ README.md
```

## 📄 License

[MIT](LICENSE)

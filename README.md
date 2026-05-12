# LocalMem - 大模型长期记忆系统

<p align="center">
  <strong>为 LLM 赋予类人记忆能力的仿生四层记忆系统</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License"/>
  <img src="https://img.shields.io/badge/python-3.9+-blue" alt="Python 3.9+"/>
  <img src="https://img.shields.io/badge/status-beta-orange" alt="Status: Beta"/>
</p>

## 简介

LocalMem 是一个**仿生四层架构**的长期记忆系统，灵感来源于人类记忆神经科学原理。它解决了大语言模型的核心缺陷——**缺乏持久、可联想、可纠正的长期记忆**。

兼容任何 OpenAI API 兼容的大模型（OpenAI GPT、DeepSeek、通义千问、智谱 GLM 等）。

### 为何选择 LocalMem？

- **真正的长期记忆**：告别上下文窗口限制，跨会话持久存储
- **记忆会进化**：访问强化、时间衰减、纠正学习，模拟人脑记忆动态
- **不求人也能纠正**：`memory correct "记错了" "这才是对的"`，系统自动学习
- **隐私本地优先**：所有数据存在本地，不上云、不外传、完全可控
- **轻量零依赖**：默认零依赖嵌入（fallback 模式），开箱即用
- **话题智能感知**：检测话题结束信号，自动压缩记忆

### 适用场景

- **个人 AI 助手**：让 AI 记住你的偏好、习惯、项目背景
- **知识管理**：自动从日常对话中提取知识图谱
- **持续对话系统**：跨会话保持上下文一致性
- **AI 角色扮演**：让角色拥有"成长"的记忆

---

## 架构

LocalMem 将记忆视为动态的"编码-巩固-重建"过程，通过四层架构实现：

```
用户输入
    │
    ▼
┌─────────────────┐
│  感觉记忆层      │  原始事件流（JSONL 追加日志）
│  (Layer 1)      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  工作记忆层      │  实时组块与LLM摘要
│  (Layer 2)      │
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  长时记忆巩固层 (Layer 3)│
│  ┌───────────────────┐  │
│  │  情景记忆库        │  │  向量数据库（ChromaDB）语义检索
│  ├───────────────────┤  │
│  │  语义知识图谱      │  │  SQLite 实体关系存储
│  ├───────────────────┤  │
│  │  智能遗忘          │  │  强度衰减 + 重要性豁免
│  └───────────────────┘  │
└────────┬─────────────────┘
         │
         ▼
┌─────────────────┐
│  回忆提取层      │  混合检索：向量 + 图谱 + 时序
│  (Layer 4)      │  交互式纠正
└─────────────────┘
```

## 功能特性

- **持久记忆**：跨会话保存对话历史和提取的知识
- **混合检索**：向量相似性搜索 + 知识图谱遍历 + 时序扫描
- **交互式纠正**：用户指出错误记忆后，系统自动降级旧知识、强化新知识
- **智能遗忘**：基于艾宾浩斯遗忘曲线，结合访问频率和重要性评分，自动归档低价值记忆
- **记忆强度衰减**：每条记忆有强度值（0.1~1.0），访问时强化，随时间衰减
- **去重合并**：存储相似记忆时自动合并文本并提升强度，避免冗余
- **话题边界检测**：检测用户结束语（好的、了解了、再见等），提前触发工作记忆压缩
- **主动呈现**：自动提取未解决的问题，注入对话上下文提醒用户
- **隐私优先**：所有数据本地存储，用户完全掌控

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API 密钥

通过环境变量设置 LLM API 密钥：

```bash
# OpenAI
set OPENAI_API_KEY=sk-xxx

# DeepSeek
set DEEPSEEK_API_KEY=sk-xxx

# 自定义接口
set OPENAI_BASE_URL=https://your-endpoint/v1
set LLM_MODEL=your-model-name
```

或直接编辑 `config.py`。

### 3. 启动交互模式

```bash
python main.py
```

## 使用指南

### 交互命令

| 命令 | 功能 |
|------|------|
| `/consolidate` | 将会话内容巩固到长期记忆 |
| `/forget` | 执行遗忘策略（归档旧记忆、衰减边权重） |
| `/status` | 查看当前工作记忆状态 |
| `/quit` | 退出（自动巩固记忆） |

### CLI 工具

LocalMem 提供命令行接口，方便与其他工具集成：

```bash
# 存储一条记忆
python memory.py store "用户偏好深色模式"

# 回忆记忆
python memory.py recall "工作的偏好设置"

# JSON 格式输出（适合程序调用）
python memory.py recall --json "温度设置"

# 纠正错误记忆
python memory.py correct "喜欢Python 2" "喜欢Python 3"

# 查看统计信息
python memory.py status

# 执行遗忘
python memory.py consolidate
```

## 配置说明

编辑 `config.py`：

```python
# 嵌入模型：fallback（零依赖）、openai、local（sentence-transformers）
EMBED_PROVIDER = "fallback"

# 工作记忆触发压缩的对话轮数
MAX_WORKING_TURNS = 12

# 记忆归档的天数阈值
FORGETTING_DAYS_THRESHOLD = 30

# 向量检索返回的结果数量
VECTOR_SEARCH_TOP_K = 5
```

## 项目结构

```
localmem/
├── config.py                  配置
├── layer1_sensory.py          感觉记忆层（JSONL 事件日志）
├── layer2_working.py          工作记忆层（LLM 摘要 + 话题检测）
├── layer3_consolidation.py    长时记忆巩固层（ChromaDB + SQLite + 遗忘）
├── layer4_recall.py           回忆提取层（混合检索 + 纠正）
├── main.py                    交互对话入口
├── memory.py                  CLI 工具
├── memory.bat                 Windows 批处理启动器
├── test_basic.py              单元测试
├── test_functional.py         功能测试
├── requirements.txt           依赖列表
└── data/                      本地存储（自动创建）
    ├── session_logs/
    ├── vector_db/
    └── memory_graph.db
```

## 测试

```bash
# 单元测试（验证核心功能）
python test_basic.py

# 功能测试（验证升级后的记忆系统效果）
python test_functional.py
```

## 升级记录

### v1.1（2026-05-12）

- **记忆强度衰减曲线**：每条记忆带强度值（初始0.5），访问增强、时间衰减
- **话题边界检测**：识别"好的""了解了""再见"等结束语，提前触发压缩
- **记忆去重合并**：相似度超阈值的记忆自动合并，避免冗余
- **退出自动巩固**：退出时自动巩固记忆，无需手动操作
- **智能遗忘**：基于强度阈值归档，高重要度和纠正记忆豁免
- **主动呈现**：自动提取未解决问题并注入对话上下文

## 许可证

MIT

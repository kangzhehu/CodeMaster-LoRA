# CodeMaster AI 助手

CodeMaster AI 是一个基于 Qwen2.5-Coder-1.5B 模型的代码生成与解释助手，通过 LoRA 微调技术优化，支持代码生成和代码解释任务。本项目提供了一个完整的pipeline，包括数据处理、模型微调、模型合并与部署，以及基于 Gradio 的交互界面和 FastAPI 的推理服务。

## 项目简介

本项目旨在构建一个智能的代码助手，能够：

- **代码生成**：根据用户指令生成高质量的代码片段（例如，生成快速排序算法）。
- **代码解释**：为给定的代码片段提供清晰、简洁的解释，描述其功能、参数和返回值。
- **交互界面**：通过 Gradio 提供用户友好的聊天界面，支持流式和非流式响应。
- **推理服务**：通过 FastAPI 和 vLLM 提供高效的模型推理 API。
- **模型评估**：使用 BLEU、CodeBLEU 和 ROUGE 等指标评估模型在代码生成和解释任务上的性能。

## 功能模块

1. **数据处理 (**`prepare_data.py`**)**
   - 从 CodeAlpaca_20K 获取代码生成任务数据。
   - 从 CodeSearchNet 获取 Python 语言的代码解释任务数据。
   - 将数据处理为统一的 JSONL 格式，分为训练集和测试集。
2. **模型微调 (**`run_finetune.py`**)**
   - 使用 QLoRA 技术对 Qwen2.5-Coder-1.5B 模型进行微调。
   - 支持 bf16 精度训练，优化显存使用。
   - 配置了评估策略和模型检查点保存。
3. **模型合并与发布 (**`merge_and_push.py`**)**
   - 将微调后的 LoRA 适配器与基础模型合并。
   - 将合并后的模型和分词器保存到指定路径。
   - 支持将模型上传至 Hugging Face Hub。
4. **推理服务 (**`api_server.py`**)**
   - 使用 FastAPI 和 vLLM 构建高效的模型推理服务。
   - 支持流式和非流式响应，满足不同场景需求。
   - 可通过命令行参数指定模型路径和 GPU 并行配置。
5. **交互界面 (**`app_gradio.py`**)**
   - 基于 Gradio 提供交互式聊天界面。
   - 支持用户输入代码相关问题，获取模型生成的代码或解释。
   - 提供流式响应选项，优化用户体验。
6. **模型评估 (**`evaluate.py`**)**
   - 针对代码生成任务，计算 BLEU 和 CodeBLEU 指标。
   - 针对代码解释任务，计算 ROUGE-1、ROUGE-2 和 ROUGE-L 指标。
   - 输出详细的评估报告，展示模型性能。

## 环境要求

- Python 3.8+
- PyTorch
- Transformers
- PEFT
- vLLM
- Gradio
- FastAPI
- Uvicorn
- datasets
- evaluate
- codebleu
- tqdm

安装依赖：

```bash
pip install torch transformers peft vllm gradio fastapi uvicorn datasets evaluate codebleu tqdm
```

## 使用说明

1. **数据准备**

   - 运行 `prepare_data.py` 处理数据集：

     ```bash
     python prepare_data.py
     ```

   - 确保 CodeSearchNet 数据已下载并解压到 `data` 目录。

2. **模型微调**

   - 运行 `run_finetune.py` 进行模型微调：

     ```bash
     python run_finetune.py --model_name_or_path Qwen/Qwen2.5-Coder-1.5B --data_path data/processed_train.jsonl
     ```

3. **模型合并与发布**

   - 运行 `merge_and_push.py` 合并模型并上传至 Hugging Face Hub：

     **Push 部分代码可以删除**

     ```bash
     python merge_and_push.py --base_model_path Qwen/Qwen2.5-Coder-1.5B --lora_path results/final_checkpoint --hf_repo_id YourUsername/CodeMaster
     ```

   - 需要提前通过 `huggingface-cli login` 登录 Hugging Face。

4. **启动推理服务**

   - 运行 `api_server.py` 启动 FastAPI 服务：

     ```bash
     python api_server.py --model merged_model
     ```

5. **启动交互界面**

   - 运行 `app_gradio.py` 启动 Gradio 界面：

     ```bash
     python app_gradio.py
     ```

   - 在浏览器中访问 `http://127.0.0.1:8060` 与模型交互。

6. **模型评估**

   - 运行 `evaluate.py` 评估模型性能：

     ```bash
     python evaluate.py --base_model_path Qwen/Qwen2.5-Coder-1.5B --lora_path results/final_checkpoint --data_path data/processed_test.jsonl
     ```

## 示例

### 代码生成

**输入**：请用 Python 写一个快速排序算法 **输出**：

```python
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)
```

### 代码解释

**输入**：

```python
def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n - 1)
```

**输出**：此函数计算给定非负整数 `n` 的阶乘。它使用递归方法：如果 `n` 为 0，返回 1（基线条件）；否则，返回 `n` 乘以 `n-1` 的阶乘。参数 `n` 是整数，返回值是 `n!`。

## 贡献

欢迎提交 issue 或 pull request！请确保代码符合 PEP 8 规范，并附上详细的说明。



from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
import asyncio
import uuid
import uvicorn
import argparse
import json
from typing import AsyncGenerator

# --- Engine Setup ---
# 使用命令行参数来指定模型路径，更灵活
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="merged_model", help="Path to the merged model or HF repo ID")
parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Number of GPUs for tensor parallelism")
args = parser.parse_args()

# 使用异步引擎以支持高并发
engine_args = AsyncEngineArgs(
    model=args.model,
    tensor_parallel_size=args.tensor_parallel_size,
    trust_remote_code=True,
    gpu_memory_utilization=0.75,  # 根据你的GPU显存调整
)
engine = AsyncLLMEngine.from_engine_args(engine_args)

# --- FastAPI App ---
app = FastAPI()


@app.post("/generate")
async def generate(request: Request):
    """
    处理生成请求，支持流式和非流式响应。
    """
    try:
        request_dict = await request.json()

        # 从请求中获取 instruction 和 input
        instruction = request_dict.pop("instruction")
        input_text = request_dict.pop("input", "")
        stream = request_dict.pop("stream", False)

        # 构建 prompt
        messages = [
            {"role": "system", "content": "You are a helpful coding assistant. Please use Markdown for all code blocks."},
            {"role": "user", "content": f"{instruction}\n{input_text}"}
        ]
        tokenizer = await engine.get_tokenizer()
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # 设置采样参数
        sampling_params = SamplingParams(
            n=1,
            temperature=request_dict.pop("temperature", 0.7),
            top_p=request_dict.pop("top_p", 0.9),
            max_tokens=request_dict.pop("max_tokens", 1024),
            **request_dict  # 允许传递其他vLLM支持的参数
        )

        request_id = f"cm-{uuid.uuid4().hex}"
        results_generator = engine.generate(prompt, sampling_params, request_id)

        # 流式响应
        if stream:
            async def stream_results() -> AsyncGenerator[str, None]:
                async for request_output in results_generator:
                    text = request_output.outputs[0].text
                    # vLLM流式输出是累加的，我们需要只发送增量部分
                    # (这是一个简化的实现，实际可能需要追踪上一次的文本)
                    yield f"data: {json.dumps({'text': text})}\n\n"

            return StreamingResponse(stream_results(), media_type="text/event-stream")

        # 非流式响应
        else:
            final_output = None
            async for request_output in results_generator:
                if await request.is_disconnected():
                    await engine.abort(request_id)
                    return JSONResponse({"error": "Client disconnected"}, status_code=499)
                final_output = request_output

            text = final_output.outputs[0].text
            return JSONResponse({"generated_text": text})

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

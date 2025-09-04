
import gradio as gr
import requests
import json
import uvicorn
from fastapi import FastAPI
from typing import Generator
from api_server import app as api_server
import threading
# --- 配置 ---
# FastAPI服务器地址 并启动
API_URL = "http://127.0.0.1:8000/generate"

def run_fastapi():
    uvicorn.run(api_server, host="0.0.0.0", port=8000)

# --- 核心通信函数 ---
def get_model_response(instruction: str, input_text: str, stream: bool) -> Generator[str, None, None]:
    """
    与FastAPI后端通信以获取模型响应。

    Args:
        instruction (str): 给模型的指令。
        input_text (str): 补充的输入信息。
        stream (bool): 是否使用流式响应。

    Yields:
        str: 模型生成的文本块。
    """
    full_response = ""
    try:
        # 准备请求体
        payload = {
            "instruction": instruction,
            "input": input_text,
            "stream": stream,
            "temperature": 0.2,
            "max_tokens": 2048
        }

        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json"
        }

        # 发送POST请求
        with requests.post(API_URL, json=payload, headers=headers, stream=stream, timeout=180) as response:
            response.raise_for_status()  # 如果响应状态码不是2xx，则抛出异常

            if stream:
                # 处理流式响应
                for line in response.iter_lines():
                    if line:
                        decoded_line = line.decode('utf-8')
                        # SSE (Server-Sent Events) 格式通常是 "data: {...}"
                        if decoded_line.startswith('data:'):
                            try:
                                json_data = json.loads(decoded_line[5:])
                                # vLLM流式输出是累加的，我们直接使用它返回的完整文本
                                full_response = json_data.get('text', '')
                                yield full_response
                            except json.JSONDecodeError:
                                # 忽略无法解析的行
                                continue
            else:
                # 处理非流式响应
                json_data = response.json()
                full_response = json_data.get("generated_text", "Error: No text found in response.")
                yield full_response

    except requests.exceptions.RequestException as e:
        # 处理网络或HTTP错误
        error_message = f"API请求失败: {e}"
        print(error_message)
        yield error_message
    except Exception as e:
        # 处理其他未知错误
        error_message = f"发生未知错误: {e}"
        print(error_message)
        yield error_message


def chat_interface(instruction: str, history: list, stream_enabled: bool):
    """
    Gradio的聊天机器人接口函数。

    Args:
        instruction (str): 用户在聊天框中输入的内容。
        history (list): 聊天的历史记录。
        stream_enabled (bool): 是否启用流式响应的复选框值。
    """
    # 将用户的输入添加到历史记录中
    history.append([instruction, ""])

    # 我们将用户的输入视为指令，input留空
    # 你也可以设计更复杂的UI来分别接收instruction和input
    input_text = ""

    # 获取模型响应
    response_generator = get_model_response(instruction, input_text, stream_enabled)

    for partial_response in response_generator:
        history[-1][1] = partial_response
        yield history, ""


# --- 构建Gradio界面 ---
with gr.Blocks(theme=gr.themes.Soft(), css="#chatbot { height: 750px; }") as demo:
    gr.Markdown("# 🚀 CodeMaster AI Assistant")
    gr.Markdown("一个基于 Qwen2.5-LoRA 的代码解释/优化助手。在下方输入你的问题，开始与AI对话吧！")

    with gr.Row():
        stream_checkbox = gr.Checkbox(label="启用流式响应 (Stream)", value=True)

    chatbot = gr.Chatbot(
        elem_id="chatbot",
        label="CodeMaster",
        bubble_full_width=False,
    )

    with gr.Row():
        instruction_textbox = gr.Textbox(
            placeholder="例如: 请用Python写一个快速排序算法",
            scale=7,
            show_label=False,
            container=False
        )
        submit_btn = gr.Button("🚀 发送", variant="primary", scale=1)

    # 绑定事件
    submit_btn.click(
        fn=chat_interface,
        inputs=[instruction_textbox, chatbot, stream_checkbox],
        outputs=[chatbot, instruction_textbox],
    )
    instruction_textbox.submit(
        fn=chat_interface,
        inputs=[instruction_textbox, chatbot, stream_checkbox],
        outputs=[chatbot, instruction_textbox],
    )

    gr.Examples(
        examples=[
            ["请用Python写一个快速排序算法"],
            ["解释一下Python中的GIL（全局解释器锁）"],
            ["优化以下Python代码，使其更高效：\n\nfor i in range(len(my_list)):\n    print(my_list[i])"],
        ],
        inputs=[instruction_textbox]
    )

if __name__ == "__main__":
    print("FAST API 启动中...")
    fast_thread = threading.Thread(target=run_fastapi, daemon=True)
    fast_thread.start()
    print(f"请在浏览器中打开 http://127.0.0.1:8060")
    demo.launch(server_name="0.0.0.0", server_port=8060)
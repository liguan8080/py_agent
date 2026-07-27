"""多轮对话示例：在终端中与 DeepSeek 模型持续聊天。

核心思路：
1. 用 messages 列表保存完整对话历史（用户 + 助手）
2. 每一轮都把「整段历史」发给模型，模型才能记住上文
3. 把本轮助手回复再 append 进 messages，供下一轮使用
"""

import os

from openai import OpenAI

# 创建 API 客户端
# - api_key: 从环境变量 DEEPSEEK_API_KEY 读取，勿把密钥写进代码
# - base_url: DeepSeek 兼容 OpenAI SDK 的接口地址
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

# 对话历史。每个元素形如：
# {"role": "user"|"assistant"|"system", "content": "文本内容"}
# 多轮记忆全靠这个列表不断变长
messages = []

# 无限循环：每转一圈 = 一轮「用户提问 → 模型回答」
while True:
    # input() 会阻塞，等待你在终端输入；提示符是「你: 」
    # 注意：这里读的是终端键盘输入，不是命令行参数（sys.argv）
    user_input = input("你: ")

    # 退出条件：输入 exit / quit / q（忽略首尾空格，大小写不敏感）
    if user_input.strip().lower() in {"exit", "quit", "q"}:
        print("已退出")
        break

    # 把本轮用户消息追加到历史，role 必须是 "user"
    messages.append({"role": "user", "content": user_input})

    # 调用聊天补全接口
    # - model: 模型名称
    # - messages: 完整历史（含本轮用户输入），模型据此生成回复
    # - stream=False: 等整段回复生成完再返回（True 则流式逐段返回）
    # - reasoning_effort: 推理强度（如 "high"），不是提问内容
    # - extra_body.thinking: 开启思考模式（DeepSeek 扩展参数）
    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=messages,
        stream=False,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}},
    )

    # 从返回结果中取出助手回复文本
    # response.choices[0].message.content 是最常用的字段
    assistant_reply = response.choices[0].message.content

    print("-" * 100)
    print("助手: ", assistant_reply)

    # 关键：必须把助手回复也写进历史
    # 否则下一轮模型看不到自己说过什么，就无法真正「多轮」
    messages.append({"role": "assistant", "content": assistant_reply})
    print("-" * 100)

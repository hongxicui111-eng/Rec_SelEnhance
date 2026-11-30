from openai import OpenAI

# 将 base_url 替换为部署节点的 IP 地址
client = OpenAI(
    base_url="http://10.82.120.233:8000/v1",
    api_key="not-needed"  # vLLM 默认不验证 key
)

# 聊天补全
response = client.chat.completions.create(
    model="/share/cuihongxi/Qwen3.5-397B-A17B",   # 如果你启动时没指定模型名，可用任意字符串
    messages=[
        {"role": "user", "content": "你好，请介绍一下你自己"}
    ],
    temperature=0.7,
    max_tokens=1024,
    stream=False
)

print(response.choices[0].message.content)
import asyncio
from hello_agents import ReActAgent, HelloAgentsLLM

async def main():
    agent = ReActAgent("assistant", HelloAgentsLLM())
    
    # 流式执行
    async for event in agent.arun_stream("分析项目结构"):
        if event.type == "LLM_CHUNK":
            print(event.data["content"], end="", flush=True)

asyncio.run(main())
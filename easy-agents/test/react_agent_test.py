"""
ReAct Agent 测试模块
用于测试 ReAct 智能体的功能是否正常
"""

import sys
import os

# 添加项目根目录到Python路径，以便正确导入模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.react_agent import ReActAgent
from llms.llm import HelloAgentsLLM
from tools.tool_executor import ToolExecutor
from tools.search_tool import search


def test_react_agent():
    """
    测试 ReAct 智能体的基本功能
    """
    print("🚀 开始测试 ReAct 智能体...")
    
    # 初始化 LLM 客户端
    llm = HelloAgentsLLM()
    
    # 初始化工具执行器
    tool_executor = ToolExecutor()
    
    # 注册搜索工具
    search_desc = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    tool_executor.registerTool("Search", search_desc, search)
    
    # 创建 ReAct 智能体
    agent = ReActAgent(llm_client=llm, tool_executor=tool_executor)
    
    # 测试问题
    test_questions = [
        "今天天气如何？",
        "人工智能最新发展是什么？",
        "华为最新的手机是哪一款？它的主要卖点是什么？",
        "美国总统是谁？"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n🧪 运行第 {i} 个测试用例: {question}")
        result = agent.run(question)
        
        if result:
            print(f"✅ 测试用例 {i} 成功，结果: {result}")
        else:
            print(f"❌ 测试用例 {i} 未返回结果")
    
    print("\n✅ ReAct 智能体测试完成")


def test_react_agent_with_custom_tools():
    """
    测试 ReAct 智能体与自定义工具的集成
    """
    print("\n🔧 测试 ReAct 智能体与自定义工具集成...")
    
    # 初始化 LLM 客户端
    llm = HelloAgentsLLM()
    
    # 初始化工具执行器
    tool_executor = ToolExecutor()
    
    # 注册搜索工具
    search_desc = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    tool_executor.registerTool("Search", search_desc, search)
    
    # 创建 ReAct 智能体
    agent = ReActAgent(llm_client=llm, tool_executor=tool_executor, max_steps=8)
    
    # 测试复杂问题
    question = "中国最近在科技领域有哪些重要突破？"
    print(f"\n🤔 问题: {question}")
    result = agent.run(question)
    
    if result:
        print(f"✅ 结果: {result}")
    else:
        print("❌ 未返回结果")
    
    print("✅ 自定义工具集成测试完成")


if __name__ == "__main__":
    print("=" * 60)
    print("🤖 ReAct 智能体测试套件")
    print("=" * 60)
    
    # 运行基本测试
    test_react_agent()
    
    # 运行自定义工具测试
    test_react_agent_with_custom_tools()
    
    print("\n" + "=" * 60)
    print("✅ 所有测试完成")
    print("=" * 60)
"""
PlanAndSolveAgent 测试模块
用于测试 PlanAndSolve 智能体的功能是否正常
"""

import sys
import os

# 添加项目根目录到Python路径，以便正确导入模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.plan_solve_agent import PlanAndSolveAgent
from llms.llm import HelloAgentsLLM


def test_plan_and_solve_agent():
    """
    测试 PlanAndSolve 智能体的基本功能
    """
    print("🚀 开始测试 PlanAndSolve 智能体...")
    
    try:
        # 初始化 LLM 客户端
        llm_client = HelloAgentsLLM()
        
        # 创建 PlanAndSolve 智能体
        agent = PlanAndSolveAgent(llm_client)
        
        # 测试问题
        question = "一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果？"
        
        print(f"🤔 问题: {question}")
        result = agent.run(question)
        
        if result:
            print(f"✅ 测试成功，结果: {result}")
        else:
            print("❌ 测试未返回结果")
    
    except ValueError as e:
        print(f"❌ 发生 ValueError: {e}")
    except Exception as e:
        print(f"❌ 发生未知错误: {e}")
    
    print("✅ PlanAndSolve 智能体测试完成")


def test_plan_and_solve_agent_additional():
    """
    测试 PlanAndSolve 智能体的其他功能
    """
    print("\n🧪 运行额外的测试用例...")
    
    try:
        # 初始化 LLM 客户端
        llm_client = HelloAgentsLLM()
        
        # 创建 PlanAndSolve 智能体
        agent = PlanAndSolveAgent(llm_client)
        
        # 测试其他问题
        questions = [
            "小明有10个橙子，他吃掉了3个，又买了8个，现在有多少个橙子？",
            "计算 24 + 36 - 15 的结果。",
            "一家商店上午卖出商品价值200元，下午卖出的商品价值是上午的1.5倍，全天共卖出多少？"
        ]
        
        for i, question in enumerate(questions, 1):
            print(f"\n📝 测试问题 {i}: {question}")
            result = agent.run(question)
            
            if result:
                print(f"✅ 结果: {result}")
            else:
                print("❌ 未返回结果")
    
    except ValueError as e:
        print(f"❌ 发生 ValueError: {e}")
    except Exception as e:
        print(f"❌ 发生未知错误: {e}")
    
    print("✅ 额外测试完成")


if __name__ == '__main__':
    print("=" * 60)
    print("🤖 PlanAndSolve 智能体测试套件")
    print("=" * 60)
    
    # 运行基本测试
    test_plan_and_solve_agent()
    
    # 运行额外测试
    test_plan_and_solve_agent_additional()
    
    print("\n" + "=" * 60)
    print("✅ 所有测试完成")
    print("=" * 60)
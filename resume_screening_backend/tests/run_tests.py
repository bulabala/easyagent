"""
智能简历筛选系统 - 测试运行脚本
"""
import subprocess
import sys
import os


def run_tests():
    """运行所有测试"""
    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 构建 pytest 命令
    cmd = [sys.executable, "-m", "pytest", 
           script_dir,  # 测试目录
           "-v",        # 详细输出
           "--tb=short", # 简短的错误追踪
           "-x"]         # 遇到第一个失败就停止
    
    print(f"🚀 开始运行测试...")
    print(f"📁 测试目录：{script_dir}")
    print(f"📋 测试命令：{' '.join(cmd)}\n")
    
    # 执行测试
    result = subprocess.run(cmd)
    
    # 返回结果
    if result.returncode == 0:
        print("\n✅ 所有测试通过！")
    else:
        print(f"\n❌ 测试失败，退出码：{result.returncode}")
    
    return result.returncode


if __name__ == "__main__":
    exit_code = run_tests()
    sys.exit(exit_code)

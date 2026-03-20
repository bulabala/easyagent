"""
快速验证配置模块修复
"""
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from core.config import settings
    
    print("✅ 配置模块导入成功！")
    print(f"\n📊 配置信息:")
    print(f"  项目名称：{settings.project_name}")
    print(f"  LLM 模型：{settings.llm_model_id}")
    print(f"  融合权重 HR: {settings.fusion_hr_weight}")
    print(f"  融合权重市场：{settings.fusion_market_weight}")
    print(f"  权重和验证：{settings.fusion_hr_weight + settings.fusion_market_weight:.3f}")
    
    # 测试维度权重
    weights = settings.dimension_weights
    print(f"\n📈 评分维度权重:")
    for key, value in weights.items():
        print(f"  {key}: {value}")
    
    total = sum(weights.values())
    print(f"  总和：{total:.3f}")
    
    if abs(total - 1.0) < 0.0001:
        print("\n✅ 所有权重验证通过！")
    else:
        print(f"\n❌ 权重和不为 1: {total}")
    
    print("\n✨ 配置模块工作正常！")
    
except Exception as e:
    print(f"\n❌ 配置模块加载失败：{e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

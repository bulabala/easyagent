"""
智能简历筛选系统 - 主程序入口
"""
import uvicorn
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    """启动 FastAPI 服务"""
    print("=" * 60)
    print("🚀 智能简历筛选系统 API 服务启动")
    print("=" * 60)
    print()
    print("📖 API 文档:")
    print("   Swagger UI: http://localhost:8000/docs")
    print("   ReDoc:      http://localhost:8000/redoc")
    print()
    print("🔧 健康检查:")
    print("   GET http://localhost:8000/health")
    print()
    print("📋 核心接口:")
    print("   POST /api/v1/screening/start     - 启动筛选")
    print("   GET  /api/v1/screening/status/{task_id} - 查询状态")
    print("   GET  /api/v1/screening/result/{task_id} - 获取结果")
    print("   POST /api/v1/screening/adjust    - 调整结果")
    print("   GET  /api/v1/candidates/{id}     - 候选人详情")
    print("   POST /api/v1/contact/batch       - 批量联系")
    print()
    print("=" * 60)
    
    # 启动服务
    uvicorn.run(
        "api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == "__main__":
    main()

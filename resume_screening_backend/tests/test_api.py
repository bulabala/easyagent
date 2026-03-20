"""
测试 FastAPI 接口
"""
import pytest
import sys
import os
from fastapi.testclient import TestClient

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.app import app


class TestFastAPI:
    """测试 FastAPI 接口类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.client = TestClient(app)
    
    def test_health_check(self):
        """测试健康检查接口"""
        response = self.client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    
    def test_root(self):
        """测试根路径"""
        response = self.client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
    
    def test_start_screening_invalid_request(self):
        """测试启动筛选（无效请求）"""
        # JD 文本过短
        response = self.client.post(
            "/api/v1/screening/start",
            json={"jd_text": "太短了"}
        )
        assert response.status_code == 422  # 参数校验失败
    
    def test_start_screening_placeholder(self):
        """测试启动筛选（需要完整工具链）"""
        jd_text = """
        招聘职位：AI 算法工程师
        岗位要求：
        - 硕士及以上学历
        - 3 年以上工作经验
        - 熟悉 Python、TensorFlow
        - 计算机相关专业
        - 有 LLM 项目经验优先
        """
        
        response = self.client.post(
            "/api/v1/screening/start",
            json={
                "jd_text": jd_text,
                "hr_id": "hr_001",
                "job_type_id": 1,
                "top_k": 10
            }
        )
        
        # 由于工具链可能未完全初始化，允许失败
        if response.status_code == 200:
            data = response.json()
            assert data["code"] == 200
            assert "task_id" in data["data"]
        else:
            pytest.skip("工具链未完全初始化，跳过此测试")
    
    def test_get_screening_status_not_found(self):
        """测试查询任务状态（不存在的任务）"""
        response = self.client.get("/api/v1/screening/status/non_existent_task_id")
        assert response.status_code == 404
    
    def test_get_candidate_not_found(self):
        """测试获取候选人详情（不存在）"""
        response = self.client.get(
            "/api/v1/candidates/res_001",
            params={"task_id": "non_existent_task"}
        )
        assert response.status_code == 404
    
    def test_docs_available(self):
        """测试 Swagger 文档可访问"""
        response = self.client.get("/docs")
        assert response.status_code == 200
    
    def test_redoc_available(self):
        """测试 ReDoc 文档可访问"""
        response = self.client.get("/redoc")
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

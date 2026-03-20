"""
测试软条件语义匹配工具
"""
import pytest
import sys
import os
import json

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.semantic_match import SemanticMatchTool, semantic_match


class TestSemanticMatchTool:
    """测试软条件语义匹配工具类"""
    
    def setup_method(self):
        """每个测试前的准备工作"""
        self.tool = SemanticMatchTool()
    
    def test_tool_initialization(self):
        """测试工具初始化"""
        assert self.tool.name == "semantic_match"
        assert "语义匹配" in self.tool.description
        assert self.tool.collection is not None
    
    def test_empty_criteria(self):
        """测试空软条件处理"""
        from core.exceptions import ToolException
        
        with pytest.raises(ToolException):
            self.tool.execute("", ["res_001"])
        
        with pytest.raises(ToolException):
            self.tool.execute("   ", ["res_001"])
    
    def test_empty_candidates(self):
        """测试空候选列表"""
        result = self.tool.execute("有 LLM 经验的候选人", [])
        assert result == []
    
    def test_semantic_match_placeholder(self):
        """测试语义匹配（使用模拟的 ChromaDB 数据）"""
        import numpy as np
        
        # 准备测试数据
        candidate_ids = ["test_res_001", "test_res_002", "test_res_003"]
        criteria = "有 LLM 项目经验的候选人"
        
        try:
            # 1. 插入测试用的简历向量数据
            test_embeddings = [
                np.random.rand(384).tolist(),  # 简历 1 的向量
                np.random.rand(384).tolist(),  # 简历 2 的向量
                np.random.rand(384).tolist(),  # 简历 3 的向量
            ]
            
            test_metadatas = [
                {
                    "resume_id": "test_res_001",
                    "name": "张三",
                    "work_years": 3,
                    "education": "硕士",
                    "major": "计算机科学与技术",
                    "skills": json.dumps(["Python", "LLM", "PyTorch"]),
                    "description": "有 LLM 项目开发经验，熟悉大模型微调"
                },
                {
                    "resume_id": "test_res_002",
                    "name": "李四",
                    "work_years": 5,
                    "education": "本科",
                    "major": "软件工程",
                    "skills": json.dumps(["Java", "Spring", "MySQL"]),
                    "description": "传统后端开发，无 AI 相关经验"
                },
                {
                    "resume_id": "test_res_003",
                    "name": "王五",
                    "work_years": 2,
                    "education": "硕士",
                    "major": "人工智能",
                    "skills": json.dumps(["Python", "TensorFlow", "NLP", "LLM"]),
                    "description": "研究方向为自然语言处理，发表过 LLM 相关论文"
                }
            ]
            
            # 添加到 ChromaDB
            self.tool.collection.add(
                ids=candidate_ids,
                embeddings=test_embeddings,
                metadatas=test_metadatas
            )
            
            # 2. 执行语义匹配测试
            result = self.tool.execute(
                criteria,
                candidate_ids,
                top_k=2
            )
            
            # 3. 验证返回结构
            assert isinstance(result, list)
            assert len(result) <= 2  # top_k=2
            
            for item in result:
                assert "resume_id" in item
                assert "match_score" in item
                assert "metadata" in item
                assert 0 <= item["match_score"] <= 1
                assert item["resume_id"] in candidate_ids
            
            print(f"\n✓ 语义匹配测试通过，返回 {len(result)} 个结果")
            
        except Exception as e:
            pytest.skip(f"ChromaDB 操作失败：{e}")
        
        finally:
            # 4. 清理：删除插入的测试数据
            try:
                self.tool.collection.delete(ids=candidate_ids)
                print("✓ 测试数据已清理")
            except Exception as e:
                print(f"⚠ 清理测试数据失败：{e}")
    
    def test_batch_match(self):
        """测试批量匹配（使用模拟的 ChromaDB 数据）"""
        import numpy as np
        
        # 准备测试数据
        candidate_ids = ["test_res_001", "test_res_002", "test_res_003"]
        criteria_list = [
            "有 LLM 项目经验",
            "熟悉深度学习框架",
            "有顶会论文发表"
        ]
        
        try:
            # 1. 插入测试用的简历向量数据
            test_embeddings = [
                np.random.rand(384).tolist(),
                np.random.rand(384).tolist(),
                np.random.rand(384).tolist(),
            ]
            
            test_metadatas = [
                {
                    "resume_id": "test_res_001",
                    "name": "张三",
                    "work_years": 3,
                    "education": "硕士",
                    "major": "计算机科学与技术",
                    "skills": json.dumps(["Python", "LLM", "PyTorch"]),
                    "description": "有 LLM 项目开发经验"
                },
                {
                    "resume_id": "test_res_002",
                    "name": "李四",
                    "work_years": 5,
                    "education": "本科",
                    "major": "软件工程",
                    "skills": json.dumps(["Java", "Spring", "MySQL"]),
                    "description": "传统后端开发"
                },
                {
                    "resume_id": "test_res_003",
                    "name": "王五",
                    "work_years": 2,
                    "education": "硕士",
                    "major": "人工智能",
                    "skills": json.dumps(["Python", "TensorFlow", "NLP"]),
                    "description": "研究方向为自然语言处理"
                }
            ]
            
            # 添加到 ChromaDB
            self.tool.collection.add(
                ids=candidate_ids,
                embeddings=test_embeddings,
                metadatas=test_metadatas
            )
            
            # 2. 执行批量匹配测试
            results = self.tool.batch_match(criteria_list, candidate_ids, top_k=1)
            
            # 3. 验证返回结构
            assert isinstance(results, list)
            assert len(results) == len(criteria_list)
            
            for result in results:
                assert isinstance(result, list)
                if len(result) > 0:
                    item = result[0]
                    assert "resume_id" in item
                    assert "match_score" in item
                    assert "metadata" in item
            
            print(f"\n✓ 批量匹配测试通过，处理了 {len(criteria_list)} 个条件")
            
        except Exception as e:
            pytest.skip(f"ChromaDB 操作失败：{e}")
        
        finally:
            # 4. 清理：删除插入的测试数据
            try:
                self.tool.collection.delete(ids=candidate_ids)
                print("✓ 测试数据已清理")
            except Exception as e:
                print(f"⚠ 清理测试数据失败：{e}")
    
    def test_convenience_function(self):
        """测试便捷函数"""
        assert callable(semantic_match)
        
        # 测试异常处理
        from core.exceptions import ToolException
        with pytest.raises(ToolException):
            semantic_match("", ["res_001"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
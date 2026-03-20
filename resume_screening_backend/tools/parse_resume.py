"""
简历解析工具 - 基于 easy_agents Tool 基类重构
集成 pdfplumber 解析 PDF/Word 简历
"""
from typing import Dict, List, Optional, Any
import os
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from easy_agents.tools.base import Tool, ToolParameter, tool_action
from easy_agents.tools.response import ToolResponse
from easy_agents.tools.errors import ToolErrorCode
from core.config import settings


class ParseResumeTool(Tool):
    """
    简历解析工具
    
    输入：PDF/Word 文件路径
    输出：结构化元数据 + 向量嵌入准备
    """
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.doc', '.docx'}
    
    def __init__(self):
        super().__init__(
            name="parse_resume",
            description="解析 PDF/Word 简历，提取结构化信息并准备向量嵌入",
            expandable=False
        )
    
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        return [
            ToolParameter(
                name="file_path",
                type="string",
                description="PDF/Word 简历文件路径",
                required=True
            ),
            ToolParameter(
                name="extract_vectors",
                type="boolean",
                description="是否同时生成向量嵌入（默认 False）",
                required=False,
                default=False
            )
        ]
    
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """
        执行简历解析
        
        Args:
            parameters: 参数字典，包含 file_path、extract_vectors
            
        Returns:
            ToolResponse: 结构化简历信息
        """
        file_path = parameters.get("file_path", "")
        extract_vectors = parameters.get("extract_vectors", False)
        
        # 参数校验
        if not file_path or len(file_path.strip()) == 0:
            return ToolResponse.error(
                code=ToolErrorCode.INVALID_PARAMS,
                message="文件路径不能为空"
            )
        
        # 验证文件存在
        if not os.path.exists(file_path):
            return ToolResponse.error(
                code=ToolErrorCode.NOT_FOUND,
                message=f"文件不存在：{file_path}"
            )
        
        # 验证文件扩展名
        file_ext = Path(file_path).suffix.lower()
        if file_ext not in self.SUPPORTED_EXTENSIONS:
            return ToolResponse.error(
                code=ToolErrorCode.UNSUPPORTED_FORMAT,
                message=f"不支持的文件格式：{file_ext}，仅支持 {self.SUPPORTED_EXTENSIONS}"
            )
        
        try:
            # 使用 pdfplumber 提取 PDF 文本
            if file_ext == '.pdf':
                raw_text = self._extract_pdf_text(file_path)
            elif file_ext in ['.doc', '.docx']:
                raw_text = self._extract_docx_text(file_path)
            else:
                return ToolResponse.error(
                    code=ToolErrorCode.UNSUPPORTED_FORMAT,
                    message=f"未实现的文件格式：{file_ext}"
                )
            
            # 从文本中提取结构化信息
            structured_info = self._extract_structured_info(raw_text)
            
            # 添加文件元数据
            result = {
                **structured_info,
                "file_name": os.path.basename(file_path),
                "file_path": file_path,
                "raw_text": raw_text,
                "file_size": os.path.getsize(file_path),
                "file_extension": file_ext
            }
            
            # 如果需要生成向量嵌入（预留接口）
            if extract_vectors:
                result["vector_ready"] = True
                result["embedding_status"] = "pending"
            
            return ToolResponse.success(
                text=f"成功解析简历：{structured_info.get('name', '未知')} ({os.path.basename(file_path)})",
                data=result,
                context={
                    "file_size_kb": round(os.path.getsize(file_path) / 1024, 2),
                    "text_length": len(raw_text),
                    "page_count": result.get("page_count", 1)
                }
            )
            
        except Exception as e:
            return ToolResponse.error(
                code=ToolErrorCode.EXECUTION_ERROR,
                message=f"简历解析失败：{str(e)}"
            )
    
    def _extract_pdf_text(self, file_path: str) -> str:
        """
        使用 pdfplumber 提取 PDF 文本
        """
        try:
            import pdfplumber
            
            text_parts = []
            page_count = 0
            
            with pdfplumber.open(file_path) as pdf:
                page_count = len(pdf.pages)
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
            
            raw_text = "\n".join(text_parts)
            
            if not raw_text or len(raw_text.strip()) == 0:
                raise Exception("PDF 内容为空")
            
            return raw_text
            
        except ImportError:
            raise Exception("pdfplumber 未安装，请运行：pip install pdfplumber")
        except Exception as e:
            raise Exception(f"PDF 文本提取失败：{str(e)}")
    
    def _extract_docx_text(self, file_path: str) -> str:
        """
        使用 python-docx 提取 Word 文档文本
        """
        try:
            from docx import Document
            
            doc = Document(file_path)
            paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
            
            raw_text = "\n".join(paragraphs)
            
            if not raw_text or len(raw_text.strip()) == 0:
                raise Exception("Word 文档内容为空")
            
            return raw_text
            
        except ImportError:
            raise Exception("python-docx 未安装，请运行：pip install python-docx")
        except Exception as e:
            raise Exception(f"Word 文档文本提取失败：{str(e)}")
    
    def _extract_structured_info(self, raw_text: str) -> Dict[str, Any]:
        """
        从原始文本中提取结构化信息
        使用规则匹配 + 关键词提取
        """
        info = {
            "name": None,
            "email": None,
            "phone": None,
            "work_years": 0,
            "education": None,
            "major": None,
            "current_company": None,
            "current_position": None,
            "skills": [],
            "work_experience": "",
            "project_experience": "",
            "publications": "",
            "competitions": "",
            "expected_salary_min": None,
            "expected_salary_max": None,
            "current_location": None,
            "preferred_location": None
        }
        
        lines = raw_text.split('\n')
        
        # 提取邮箱
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        for line in lines[:15]:  # 检查前 15 行
            emails = re.findall(email_pattern, line)
            if emails:
                info["email"] = emails[0]
                break
        
        # 提取电话
        phone_pattern = r'1[3-9]\d{9}'
        for line in lines[:15]:
            phones = re.findall(phone_pattern, line)
            if phones:
                info["phone"] = phones[0]
                break
        
        # 提取工作年限
        work_year_patterns = [
            r'(\d+)\s*年.*?(?:工作 | 经验 | 从业)',
            r'(?:工作 | 从业 | 拥有).*?(\d+)\s*年',
            r'(\d+)year',
        ]
        for pattern in work_year_patterns:
            match = re.search(pattern, raw_text, re.IGNORECASE)
            if match:
                info["work_years"] = int(match.group(1))
                break
        
        # 提取学历
        edu_keywords = ['博士', '硕士', '本科', '专科', '大专', 'MBA', 'EMBA']
        edu_hierarchy = {'博士': 5, '硕士': 4, 'MBA': 4, 'EMBA': 5, '本科': 3, '专科': 2, '大专': 2}
        highest_edu = None
        highest_level = 0
        
        for edu in edu_keywords:
            if edu in raw_text:
                level = edu_hierarchy.get(edu, 0)
                if level > highest_level:
                    highest_level = level
                    highest_edu = edu
        
        info["education"] = highest_edu
        
        # 提取专业
        major_patterns = [
            r'(?:专业|系).*?([计算机、软件、电子、通信、自动化、数学、物理、生物、医学、金融、经济、管理、法律、外语、艺术]+)',
            r'([计算机科学与技术、软件工程、网络工程、电子信息工程、通信工程、自动化、人工智能]+)'
        ]
        for pattern in major_patterns:
            match = re.search(pattern, raw_text)
            if match:
                info["major"] = match.group(1)
                break
        
        # 提取当前公司和职位
        company_patterns = [
            r'(?:现任 | 就职于 | 任职于 | 工作于).*?([^\s，,。]+(?:公司 | 集团 | 企业 | 科技 | 网络))',
            r'([^\s，,。]+(?:公司 | 集团 | 企业 | 科技 | 网络)).*?(?:工程师 | 经理 | 总监 | 主管)'
        ]
        for pattern in company_patterns:
            match = re.search(pattern, raw_text)
            if match:
                info["current_company"] = match.group(1)
                break
        
        position_patterns = [
            r'(?:现任 | 担任).*?([^\s，,。]+(?:工程师 | 经理 | 总监 | 主管 | 架构师 | 分析师))',
            r'([^\s，,。]+(?:工程师 | 经理 | 总监 | 主管 | 架构师 | 分析师)).*?(?:负责 | 主导)'
        ]
        for pattern in position_patterns:
            match = re.search(pattern, raw_text)
            if match:
                info["current_position"] = match.group(1)
                break
        
        # 提取技能
        skill_categories = {
            "programming": ['Python', 'Java', 'C++', 'JavaScript', 'TypeScript', 'Go', 'Rust', 'Scala'],
            "framework": ['TensorFlow', 'PyTorch', 'Keras', 'Scikit-learn', 'Pandas', 'NumPy', 'Django', 'Flask', 'Spring'],
            "domain": ['机器学习', '深度学习', '自然语言处理', '计算机视觉', '数据分析', '算法', '大模型', 'LLM', 'AIGC'],
            "tool": ['Git', 'Docker', 'Kubernetes', 'Linux', 'MySQL', 'PostgreSQL', 'Redis', 'MongoDB']
        }
        
        extracted_skills = set()
        for category, skills in skill_categories.items():
            for skill in skills:
                if skill in raw_text:
                    extracted_skills.add(skill)
        
        info["skills"] = list(extracted_skills)
        
        # 提取薪资期望
        salary_patterns = [
            r'(?:薪资 | 工资 | 月薪).*?(\d+)[kK].*?[-至~](\d+)[kK]',
            r'(\d+)[kK].*?[-至~](\d+)[kK].*?(?:月薪 | 薪资)',
            r'(\d+)-(\d+)万'
        ]
        for pattern in salary_patterns:
            match = re.search(pattern, raw_text)
            if match:
                info["expected_salary_min"] = int(match.group(1))
                info["expected_salary_max"] = int(match.group(2))
                break
        
        # 提取地点
        location_patterns = [
            r'(?:现居 | 当前 | 目前).*?([北京、上海、广州、深圳、杭州、成都、南京、武汉、西安]+)',
            r'([北京、上海、广州、深圳、杭州、成都、南京、武汉、西安]+).*?(?:求职 | 期望)'
        ]
        for pattern in location_patterns:
            match = re.search(pattern, raw_text)
            if match:
                info["current_location"] = match.group(1)
                break
        
        preferred_location_patterns = [
            r'(?:期望 | 意向).*?工作.*?([北京、上海、广州、深圳、杭州、成都、南京、武汉、西安]+)',
            r'工作地点.*?([北京、上海、广州、深圳、杭州、成都、南京、武汉、西安]+)'
        ]
        for pattern in preferred_location_patterns:
            match = re.search(pattern, raw_text)
            if match:
                info["preferred_location"] = match.group(1)
                break
        
        # 分段提取经历
        sections = self._split_sections(raw_text)
        info["work_experience"] = sections.get("work_experience", "")
        info["project_experience"] = sections.get("project_experience", "")
        info["publications"] = sections.get("publications", "")
        info["competitions"] = sections.get("competitions", "")
        
        return info
    
    def _split_sections(self, text: str) -> Dict[str, str]:
        """
        将文本按章节分割
        """
        sections = {
            "work_experience": "",
            "project_experience": "",
            "publications": "",
            "competitions": ""
        }
        
        section_keywords = {
            "work_experience": ['工作经历', '工作经验', '工作履历'],
            "project_experience": ['项目经验', '项目经历', '项目案例'],
            "publications": ['论文', '专利', '著作', '发表'],
            "competitions": ['竞赛', '获奖', '奖项', '比赛']
        }
        
        current_section = None
        current_content = []
        
        for line in text.split('\n'):
            line_stripped = line.strip()
            
            # 检查是否是新章节的开始
            is_section_start = False
            for section_type, keywords in section_keywords.items():
                for keyword in keywords:
                    if keyword in line_stripped and len(line_stripped) < 50:
                        # 保存上一个章节
                        if current_section:
                            sections[current_section] = '\n'.join(current_content)
                        
                        # 开始新章节
                        current_section = section_type
                        current_content = []
                        is_section_start = True
                        break
                
                if is_section_start:
                    break
            
            # 添加内容到当前章节
            if not is_section_start:
                if current_section and line_stripped:
                    current_content.append(line)
        
        # 保存最后一个章节
        if current_section:
            sections[current_section] = '\n'.join(current_content)
        
        return sections
    
    @tool_action("batch_parse", "批量解析简历文件")
    def batch_parse(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """
        批量解析简历
        
        Args:
            file_paths: 简历文件路径列表
            
        Returns:
            解析结果列表
        """
        results = []
        
        for file_path in file_paths:
            try:
                result = self.run({"file_path": file_path})
                if result.status.value == "success":
                    results.append(result.data)
                else:
                    results.append({
                        "file_path": file_path,
                        "error": result.text
                    })
            except Exception as e:
                results.append({
                    "file_path": file_path,
                    "error": str(e)
                })
        
        return results
    
    @tool_action("validate_format", "验证简历文件格式")
    def validate_format(self, file_path: str) -> bool:
        """
        验证简历文件格式
        
        Args:
            file_path: 文件路径
            
        Returns:
            是否支持该格式
        """
        if not os.path.exists(file_path):
            return False
        
        file_ext = Path(file_path).suffix.lower()
        return file_ext in self.SUPPORTED_EXTENSIONS


# 全局工具实例
parse_resume_tool = ParseResumeTool()


if __name__ == "__main__":
    # 测试代码
    print("简历解析工具")
    print(f"支持的格式：{ParseResumeTool.SUPPORTED_EXTENSIONS}")
    
    # 示例测试（需要实际文件）
    test_file = "test_resume.pdf"
    if os.path.exists(test_file):
        result = parse_resume_tool.run({"file_path": test_file})
        print(result.to_json())
    else:
        print(f"\n测试文件不存在：{test_file}")
        print("请将测试简历文件放到当前目录后重试")

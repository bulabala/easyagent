"""
大模型输出解析器
封装了解析大模型返回结果的通用功能
"""
import re
import ast
import json
from typing import Any, Dict, List, Tuple, Union, Optional, Callable


class LLMOutputParser:
    """
    大模型输出解析器
    提供多种解析大模型返回结果的方法
    """
    
    def __init__(self):
        """
        初始化解析器，设置自定义解析函数存储
        """
        self.custom_parsers = {}
    
    def register_custom_parser(self, name: str, parser_func: Callable[[str], Any]):
        """
        注册自定义解析函数
        
        Args:
            name: 解析器名称
            parser_func: 解析函数，接收字符串输入，返回解析结果
        """
        if not callable(parser_func):
            raise TypeError("parser_func必须是一个可调用函数")
        self.custom_parsers[name] = parser_func
    
    def unregister_custom_parser(self, name: str):
        """
        注销自定义解析函数
        
        Args:
            name: 解析器名称
        """
        if name in self.custom_parsers:
            del self.custom_parsers[name]
    
    def use_custom_parser(self, name: str, response_text: str):
        """
        使用自定义解析器解析响应文本
        
        Args:
            name: 解析器名称
            response_text: 响应文本
            
        Returns:
            解析结果
        """
        if name not in self.custom_parsers:
            raise ValueError(f"未找到名为'{name}'的自定义解析器")
        return self.custom_parsers[name](response_text)
    
    @staticmethod
    def parse_list_from_llm_response(response_text: str, expected_type: str = "python") -> List[str]:
        """
        从大模型响应中解析列表
        
        Args:
            response_text: 大模型返回的文本
            expected_type: 期望的代码类型 ("python", "json")
            
        Returns:
            解析得到的字符串列表
        """
        try:
            if expected_type.lower() == "python":
                # 找到```python和```之间的内容
                code_block_match = re.search(r"```python\s*(.*?)```", response_text, re.DOTALL)
                if code_block_match:
                    plan_str = code_block_match.group(1).strip()
                    # 使用ast.literal_eval来安全地执行字符串，将其转换为Python列表
                    parsed_result = ast.literal_eval(plan_str)
                    return parsed_result if isinstance(parsed_result, list) else []
                
                # 如果没有找到python代码块，尝试普通代码块
                code_block_match = re.search(r"```\s*(.*?)```", response_text, re.DOTALL)
                if code_block_match:
                    plan_str = code_block_match.group(1).strip()
                    # 尝试移除可能的语言标识
                    if plan_str.startswith("python"):
                        plan_str = plan_str[6:].strip()
                    parsed_result = ast.literal_eval(plan_str)
                    return parsed_result if isinstance(parsed_result, list) else []
                    
            elif expected_type.lower() == "json":
                # 查找JSON代码块
                json_block_match = re.search(r"```json\s*(.*?)```", response_text, re.DOTALL)
                if json_block_match:
                    json_str = json_block_match.group(1).strip()
                    parsed_result = json.loads(json_str)
                    return parsed_result if isinstance(parsed_result, list) else []
                
                # 或者直接尝试解析整个响应为JSON
                try:
                    parsed_result = json.loads(response_text)
                    return parsed_result if isinstance(parsed_result, list) else []
                except json.JSONDecodeError:
                    pass
            
            # 如果都没有匹配，返回空列表
            return []
        
        except (ValueError, SyntaxError, IndexError, json.JSONDecodeError) as e:
            print(f"❌ 解析列表时出错: {e}")
            print(f"原始响应: {response_text}")
            return []
        except Exception as e:
            print(f"❌ 解析列表时发生未知错误: {e}")
            return []
    
    @staticmethod
    def parse_thought_action(response_text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        解析ReAct模式中的Thought和Action
        
        Args:
            response_text: 大模型返回的文本
            
        Returns:
            (thought, action)元组
        """
        thought_match = re.search(r"Thought: (.*)", response_text)
        action_match = re.search(r"Action: (.*)", response_text)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action
    
    @staticmethod
    def parse_action(action_text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        解析Action字符串，提取工具名称和输入
        
        Args:
            action_text: Action文本
            
        Returns:
            (tool_name, tool_input)元组
        """
        match = re.match(r"(\w+)\[(.*)\]", action_text)
        if match:
            return match.group(1), match.group(2)
        return None, None
    
    @staticmethod
    def extract_final_answer(action_text: str) -> Optional[str]:
        """
        从Finish动作中提取最终答案
        
        Args:
            action_text: Action文本
            
        Returns:
            最终答案
        """
        match = re.match(r"Finish\[(.*)\]", action_text)
        if match:
            return match.group(1)
        return None
    
    @staticmethod
    def parse_json_from_response(response_text: str) -> Union[dict, list, None]:
        """
        从响应中解析JSON数据
        
        Args:
            response_text: 大模型返回的文本
            
        Returns:
            解析的JSON数据
        """
        try:
            # 首先尝试查找JSON代码块
            json_block_match = re.search(r"```json\s*(.*?)```", response_text, re.DOTALL)
            if json_block_match:
                json_str = json_block_match.group(1).strip()
                return json.loads(json_str)
            
            # 如果没有找到代码块，尝试直接解析整个响应
            return json.loads(response_text)
        
        except json.JSONDecodeError:
            # 尝试查找可能的JSON结构
            json_patterns = [
                r'\{.*?\}',  # 匹配最短的{}块
                r'\[.*?\]',  # 匹配最短的[]块
            ]
            
            for pattern in json_patterns:
                matches = re.findall(pattern, response_text, re.DOTALL)
                for match in matches:
                    try:
                        return json.loads(match)
                    except json.JSONDecodeError:
                        continue
            
            print(f"❌ 解析JSON时出错: 无法从响应中解析出有效的JSON")
            return None
        except Exception as e:
            print(f"❌ 解析JSON时发生未知错误: {e}")
            return None
    
    def parse_with_regex_patterns(self, response_text: str, patterns: Dict[str, str]) -> Dict[str, str]:
        """
        使用用户提供的正则表达式模式解析响应文本
        
        Args:
            response_text: 大模型返回的文本
            patterns: 键值对，键是结果字段名，值是对应的正则表达式
            
        Returns:
            解析结果字典
        """
        result = {}
        for field_name, pattern in patterns.items():
            match = re.search(pattern, response_text)
            result[field_name] = match.group(1) if match else None
        return result
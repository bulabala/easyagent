"""
自定义解析器使用示例
展示了如何使用LLMOutputParser的自定义解析功能
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.llm_output_parser import LLMOutputParser


def custom_date_parser(response_text: str):
    """
    自定义日期解析器
    从文本中提取YYYY-MM-DD格式的日期
    """
    import re
    pattern = r'\d{4}-\d{2}-\d{2}'
    matches = re.findall(pattern, response_text)
    return matches


def custom_email_parser(response_text: str):
    """
    自定义邮箱解析器
    从文本中提取邮箱地址
    """
    import re
    pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    matches = re.findall(pattern, response_text)
    return matches


def custom_structured_data_parser(response_text: str):
    """
    自定义结构化数据解析器
    解析特定格式的数据，如 name: value 的格式
    """
    import re
    pattern = r'(\w+):\s*([^\n,]+)'
    matches = re.findall(pattern, response_text)
    return {key.strip(): value.strip() for key, value in matches}


def main():
    """
    主函数，演示自定义解析器的使用
    """
    # 创建解析器实例
    parser = LLMOutputParser()
    
    # 示例1: 注册并使用自定义日期解析器
    parser.register_custom_parser("date_parser", custom_date_parser)
    
    sample_text_with_dates = """
    今天的日期是2023-10-15，明天是2023-10-16，
    下周的会议安排在2023-10-22。
    """
    
    dates = parser.use_custom_parser("date_parser", sample_text_with_dates)
    print("提取的日期:", dates)
    
    # 示例2: 注册并使用自定义邮箱解析器
    parser.register_custom_parser("email_parser", custom_email_parser)
    
    sample_text_with_emails = """
    如果有任何问题，请联系 john@example.com 或
    admin@test.org 获取帮助。
    """
    
    emails = parser.use_custom_parser("email_parser", sample_text_with_emails)
    print("提取的邮箱:", emails)
    
    # 示例3: 注册并使用自定义结构化数据解析器
    parser.register_custom_parser("structured_parser", custom_structured_data_parser)
    
    sample_structured_text = """
    name: John Doe
    age: 30
    city: New York
    occupation: Engineer
    """
    
    structured_data = parser.use_custom_parser("structured_parser", sample_structured_text)
    print("提取的结构化数据:", structured_data)
    
    # 示例4: 使用内置的正则表达式模式解析功能
    sample_react_text = """
    Thought: 我需要先搜索一下这个问题的相关信息
    Action: Search[最新的AI技术进展]
    """
    
    patterns = {
        'thought': r'Thought: (.*)',
        'action': r'Action: (.*)'
    }
    
    parsed_data = parser.parse_with_regex_patterns(sample_react_text, patterns)
    print("使用正则模式解析的结果:", parsed_data)
    
    # 示例5: 使用匿名函数作为自定义解析器
    parser.register_custom_parser("word_count", lambda text: len(text.split()))
    
    sample_text = "I love you"
    word_count = parser.use_custom_parser("word_count", sample_text)
    print(f"'{sample_text}' 包含 {word_count} 个单词")
    
    # 示例6: 注销自定义解析器
    parser.unregister_custom_parser("word_count")
    
    print("\n所有示例执行完毕！")


if __name__ == "__main__":
    main()
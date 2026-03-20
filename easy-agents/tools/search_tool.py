from typing import Dict, Any, List
from ddgs import DDGS
import os
import requests
from bs4 import BeautifulSoup
import re
import jieba
from .base import Tool, tool_action
try:
    from .tool_executor import ToolExecutor
except ImportError:
    from tool_executor import ToolExecutor


class SearchTool(Tool):
    """
    一个基于Bing的搜索和DuckDuckGo的实战网页搜索引擎工具。
    它会智能地解析搜索结果，优先返回直接答案或知识图谱信息。
    """
    
    def __init__(self):
        """
        初始化搜索工具
        """
        super().__init__(
            name="search_tool", 
            description="网页搜索引擎工具，用于获取实时信息和网络资源", 
            expandable=False
        )

    def run(self, parameters: Dict[str, Any]) -> str:
        """
        执行搜索操作
        
        Args:
            parameters: 参数字典，应包含query键指定搜索内容
            
        Returns:
            搜索结果
        """
        query = parameters.get("query")
        if not query:
            return "错误：必须提供搜索查询内容"
        
        return self._search(query)
    
    def get_parameters(self) -> List:
        """
        获取工具参数定义
        """
        from pydantic import Field
        from typing import Optional
        
        class SearchToolParams:
            query: str = Field(..., description="搜索查询文本")
        
        return []

    @tool_action("web_search", "执行网页搜索")
    def _search(self, query: str) -> str:
        """
        执行搜索
        
        Args:
            query: 搜索查询文本
            
        Returns:
            搜索结果字符串
        """
        texts = []
        pattern = re.compile(r'[\u4e00-\u9fa5]+')

        """
        bing搜索参数如下：
        q 参数：表示查询的关键词。例如：search?q=测试。
        setlang 参数：设置必应界面的语言。例如：setlang=en-us 设置为美国英语。
        setmkt 参数：设置返回结果的地区。例如：setmkt=zh-CN 设置为中文网页。
        when 参数：限定时间范围，如 when:1d 表示搜索最近一天的结果，when:7d 表示最近一周的结果。 
        filetype 参数：返回特定文件类型的网页，例如 主题 filetype:pdf 查找 PDF 格式的报表。 
        - 符号：在关键词前加上 - 符号可以排除特定内容。例如：手机 -广告 可排除所有带"广告"的搜索结果。 
        双引号：用双引号将短语括起来实现精确匹配。例如："人工智能发展趋势" 会严格按照该短语进行匹配。 
        NEAR 操作符：用于搜索两个关键词距离相近的结果。例如："苹果 NEAR 手机" 搜索"苹果"和"手机"在文本中距离相近的结果。 
        cc 参数：指定搜索结果的地理位置，例如 cc=CN 表示中国。 
        responseFilter 参数：过滤返回的结果类型，如 responseFilter=Images 返回图片搜索结果。 
        first 参数：表示从第几个结果开始显示，例如 first=100 从第100条结果开始显示。 
        """

        print(f"🔍 正在执行 [Bing] 搜索: {query}")
        url = "https://www.bing.com/search?q={query}".format(query=query)
        res = requests.get(url).text
        soup = BeautifulSoup(res, "html.parser")
        for i in range(len(soup.find_all("h2"))):
            texts.append(soup.find_all("h2")[i].text + soup.find_all("p")[i].text)

        print(f"🔍 正在执行 [DuckDuckGo] 网页搜索: {query}")
        try:
            params = {
                "query": query,
                "safesearch": "off", # 安全搜索级别
                "backend": "auto",  # 后端选择
                "region": "zh-cn", # 地区代码
                "max_results": 10,
                "timelimit": None,
            }
            
            results = DDGS().text(**params)

            # 直接返回摘要
            for item in results:
                texts.append(item["title"] + item["body"])
            return "\n\n".join(texts)
            # 网页内容爬取然后匹配中文
            for item in results:
                url = item["href"]
                text = requests.get(url).text
                text = " ".join(pattern.findall(text))
                texts.append(text)
            return "\n\n".join(texts)
            # 智能解析:优先寻找最直接的答案
            if "answer_box_list" in results:
                return "\n".join(results["answer_box_list"])
            if "answer_box" in results and "answer" in results["answer_box"]:
                return results["answer_box"]["answer"]
            if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
                return results["knowledge_graph"]["description"]
            if "organic_results" in results and results["organic_results"]:
                # 如果没有直接答案，则返回前三个有机结果的摘要
                snippets = [
                    f"[{i+1}] {res.get('title', '')}\n{res.get('snippet', '')}"
                    for i, res in enumerate(results["organic_results"][:3])
                ]
                return "\n\n".join(snippets)
            
            return f"对不起，没有找到关于 '{query}' 的信息。"

        except Exception as e:
            return f"搜索时发生错误: {e}"


def init_search_tool():
    """
    初始化搜索工具
    
    Returns:
        配置好的SearchTool实例
    """
    return SearchTool()


# --- 工具初始化与使用示例 ---
if __name__ == '__main__':
    
    # 1. 初始化工具执行器
    toolExecutor = ToolExecutor()

    # 2. 注册我们的实战搜索工具
    search_tool = init_search_tool()
    search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    toolExecutor.registerTool("Search", search_description, search_tool.run)
    
    # 3. 打印可用的工具
    print("\n--- 可用的工具 ---")
    print(toolExecutor.getAvailableTools())

    # 4. 智能体的Action调用，这次我们问一个实时性的问题
    print("\n--- 执行 Action: Search['英伟达最新的GPU型号是什么'] ---")
    tool_name = "Search"
    tool_input = {"query": "英伟达最新的GPU型号是什么"}

    tool_function = toolExecutor.getTool(tool_name)
    if tool_function:
        observation = tool_function(tool_input)
        print("--- 观察 (Observation) ---")
        print(observation)
    else:
        print(f"错误:未找到名为 '{tool_name}' 的工具。")
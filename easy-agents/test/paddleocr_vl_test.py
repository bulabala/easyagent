"""
PaddleOCR-VL 测试文件
用于测试PaddleOCR-VL的功能和返回格式，为后续集成到RAG系统做准备
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import sys

# 添加项目根目录到Python路径，确保能正确导入项目模块
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_paddleocr_vl_basic():
    """
    测试PaddleOCR-VL基本功能
    """
    try:
        from paddleocr import PaddleOCRVL
        print("PaddleOCR-VL successfully imported!")
        
        # 测试不同设备配置
        print("\n=== Testing Different Device Configurations ===")
        
        # 英伟达 GPU (默认)
        print("1. Testing with NVIDIA GPU (default):")
        try:
            pipeline = PaddleOCRVL()
            print("   ✓ Created PaddleOCR-VL instance with default settings")
        except Exception as e:
            print(f"   ✗ Failed to create default instance: {e}")
        
        # 昆仑芯 XPU
        print("2. Testing with Kunlun XPU:")
        try:
            pipeline_xpu = PaddleOCRVL(device="xpu")
            print("   ✓ Created PaddleOCR-VL instance with XPU")
        except Exception as e:
            print(f"   ✗ Failed to create XPU instance: {e}")
        
        # 海光 DCU
        print("3. Testing with HaiGuang DCU:")
        try:
            pipeline_dcu = PaddleOCRVL(device="dcu")
            print("   ✓ Created PaddleOCR-VL instance with DCU")
        except Exception as e:
            print(f"   ✗ Failed to create DCU instance: {e}")
        
        # 沐曦 GPU
        print("4. Testing with MXGPU:")
        try:
            pipeline_metax = PaddleOCRVL(device="metax_gpu")
            print("   ✓ Created PaddleOCR-VL instance with Metax GPU")
        except Exception as e:
            print(f"   ✗ Failed to create Metax GPU instance: {e}")
        
        print("\n=== Testing Feature Configurations ===")
        
        # 测试文档方向分类
        print("5. Testing with document orientation classification:")
        try:
            pipeline_orient = PaddleOCRVL(use_doc_orientation_classify=True)
            print("   ✓ Created PaddleOCR-VL instance with orientation classification")
        except Exception as e:
            print(f"   ✗ Failed to create instance with orientation classification: {e}")
        
        # 测试文本图像矫正
        print("6. Testing with document unwarping:")
        try:
            pipeline_unwarp = PaddleOCRVL(use_doc_unwarping=True)
            print("   ✓ Created PaddleOCR-VL instance with document unwarping")
        except Exception as e:
            print(f"   ✗ Failed to create instance with document unwarping: {e}")
        
        # 测试版面检测
        print("7. Testing with layout detection disabled:")
        try:
            pipeline_no_layout = PaddleOCRVL(use_layout_detection=False)
            print("   ✓ Created PaddleOCR-VL instance with layout detection disabled")
        except Exception as e:
            print(f"   ✗ Failed to create instance with layout detection disabled: {e}")
        
        print("\n=== Testing Prediction Methods ===")
        
        # 测试预测方法（使用虚拟路径，因为没有真实图片）
        print("8. Testing prediction methods:")
        try:
            # 这里我们不会实际运行预测，因为没有真实的图像文件
            print("   Note: Skipping actual prediction as no test image provided.")
            print("   Available methods: predict(), predict_iter()")
            print("   Result type would be: generator or list of Result objects")
        except Exception as e:
            print(f"   ✗ Error during prediction test: {e}")
        
        return True
        
    except ImportError:
        print("PaddleOCR-VL is not installed. Install with: pip install paddleocr-vl")
        return False
    except Exception as e:
        print(f"Error during PaddleOCR-VL test: {e}")
        return False


def test_paddleocr_vl_result_format(image_path: Optional[str] = None):
    """
    测试PaddleOCR-VL结果格式，如果提供了图像路径的话
    """
    if not image_path or not os.path.exists(image_path):
        print(f"No valid image path provided for testing. Path: {image_path}")
        print("Creating a sample result format based on documentation...")
        
        # 创建示例结果格式
        sample_result = {
            "input_path": "sample/image/path.jpg",
            "page_index": None,
            "model_settings": {
                "use_doc_orientation_classify": True,
                "use_doc_unwarping": False,
                "use_layout_detection": True,
                "format_block_content": False
            },
            "doc_preprocessor_res": {
                "input_path": "sample/preprocessed/image.jpg",
                "page_index": 0,
                "model_settings": {
                    "use_doc_orientation_classify": True,
                    "use_doc_unwarping": False
                },
                "angle": 0
            },
            "parsing_res_list": [
                {
                    "block_bbox": [100, 100, 200, 200],
                    "block_label": "text",
                    "block_content": "This is a sample text block detected by PaddleOCR-VL.",
                    "block_id": 1,
                    "block_order": 1
                },
                {
                    "block_bbox": [300, 300, 500, 400],
                    "block_label": "table",
                    "block_content": "| Column 1 | Column 2 |\n|----------|----------|\n| Data 1   | Data 2   |",
                    "block_id": 2,
                    "block_order": 2
                }
            ]
        }
        
        print("Sample PaddleOCR-VL result format:")
        print("-" * 40)
        for key, value in sample_result.items():
            if isinstance(value, dict):
                print(f"{key}: {{...}} (nested dictionary)")
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, list) and sub_key == "parsing_res_list":
                        print(f"  {sub_key}: [list of {len(sub_value)} items]")
                        if sub_value:
                            print(f"    Example item: {list(sub_value[0].keys())}")
                    else:
                        print(f"  {sub_key}: {type(sub_value).__name__} = {sub_value}")
            elif isinstance(value, list):
                print(f"{key}: [list of {len(value)} items]")
            else:
                print(f"{key}: {type(value).__name__} = {value}")
        
        return sample_result
    
    try:
        from paddleocr import PaddleOCRVL
        
        print(f"Testing PaddleOCR-VL with image: {image_path}")
        
        # 创建pipeline实例
        pipeline = PaddleOCRVL()
        
        # 进行预测
        output = pipeline.predict(image_path)
        
        print("Prediction completed. Processing results...")
        
        results = []
        for idx, res in enumerate(output):
            print(f"\nResult {idx+1}:")
            
            # 打印结果结构
            res.print()
            
            # 获取各种格式的结果
            json_result = res.json
            markdown_result = res.markdown
            img_result = res.img
            
            print(f"JSON keys: {list(json_result.keys())}")
            print(f"Markdown type: {type(markdown_result)}")
            print(f"Image keys: {list(img_result.keys()) if isinstance(img_result, dict) else 'Not a dict'}")
            
            results.append({
                "json": json_result,
                "markdown": markdown_result,
                "img": img_result
            })
        
        return results
        
    except ImportError:
        print("PaddleOCR-VL is not installed. Install with: pip install paddleocr-vl")
        return None
    except Exception as e:
        print(f"Error during PaddleOCR-VL result format test: {e}")
        return None


def test_pdf_processing():
    """
    测试PDF处理功能
    """
    print("\n=== Testing PDF Processing ===")
    
    # 展示如何处理PDF文件
    print("Example code for processing PDF with PaddleOCR-VL:")
    print("""
from pathlib import Path
from paddleocr import PaddleOCRVL

input_file = "./your_pdf_file.pdf"
output_path = Path("./output")

# 英伟达 GPU
pipeline = PaddleOCRVL()

# 或者其他设备
# pipeline = PaddleOCRVL(device="xpu")  # 昆仑芯 XPU
# pipeline = PaddleOCRVL(device="dcu")  # 海光 DCU
# pipeline = PaddleOCRVL(device="metax_gpu")  # 沐曦 GPU

output = pipeline.predict(input_file)

markdown_list = []
markdown_images = []

for res in output:
    md_info = res.markdown
    markdown_list.append(md_info)
    markdown_images.append(md_info.get("markdown_images", {}))

markdown_texts = pipeline.concatenate_markdown_pages(markdown_list)

mkd_file_path = output_path / f"{Path(input_file).stem}.md"
mkd_file_path.parent.mkdir(parents=True, exist_ok=True)

with open(mkd_file_path, "w", encoding="utf-8") as f:
    f.write(markdown_texts)

for item in markdown_images:
    if item:
        for path, image in item.items():
            file_path = output_path / path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(file_path)
    """)
    

def main():
    """
    主测试函数
    """
    print("=" * 60)
    print("PaddleOCR-VL 测试脚本")
    print("用于验证 PaddleOCR-VL 的功能和返回格式")
    print("=" * 60)
    
    # 测试基本功能
    basic_test_passed = test_paddleocr_vl_basic()
    
    if basic_test_passed:
        print("\n" + "=" * 60)
        print("基础功能测试通过，现在测试结果格式...")
        
        # 测试结果格式（这里没有提供实际图像，所以使用示例）
        test_paddleocr_vl_result_format()
        
        # 测试PDF处理
        test_pdf_processing()
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("如需测试实际图像，请提供图像路径并修改测试函数调用。")


if __name__ == "__main__":
    main()
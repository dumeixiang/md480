import json
import re

def convert_qa_to_chat_format(input_file, output_file, system_message=None):
    """
    Convert Q&A JSON data to chat format for LLM fine-tuning
    
    Args:
        input_file: Path to input JSONL file (each line is a JSON object)
        output_file: Path to output JSONL file
        system_message: Custom system message (optional)
    """
    
    if system_message is None:
        system_message = "You are an expert in growth hacking and data-driven business strategies. Provide detailed, professional answers about growth methodologies and data science."
    
    all_chat_data = []
    
    # Read the input JSONL file line by line
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
                
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"第 {line_num} 行 JSON解析错误: {e}")
                continue
            
            output_content = data.get("output", "")
            
            if not output_content:
                print(f"第 {line_num} 行: 未找到output字段")
                continue
            
            # 提取第一个完整的JSON对象
            json_data = extract_first_json(output_content)
            
            if json_data is None:
                print(f"第 {line_num} 行: 无法提取有效的JSON数据")
                continue
            
            # 检测格式并提取Q&A对
            qa_list = []
            if isinstance(json_data, dict) and "问答对" in json_data:
                qa_list = json_data["问答对"]
            elif isinstance(json_data, list):
                # 检查是否是问题-回答列表格式
                if all(isinstance(item, dict) and "问题" in item and "回答" in item for item in json_data):
                    qa_list = json_data
            else:
                print(f"第 {line_num} 行: 未知的数据格式")
                continue

            # Convert to chat format
            for qa in qa_list:
                question = qa.get("问题", "").strip()
                answer = qa.get("回答", "").strip()
                
                if question and answer:
                    chat_entry = {
                        "messages": [
                            {"role": "system", "content": system_message},
                            {"role": "user", "content": question},
                            {"role": "assistant", "content": answer}
                        ]
                    }
                    all_chat_data.append(chat_entry)
    
    # Write all converted data to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in all_chat_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"成功转换 {len(all_chat_data)} 个Q&A对，保存到 {output_file}")
    return all_chat_data

def extract_first_json(text):
    """
    从文本中提取第一个完整的JSON对象
    """
    text = text.strip()
    
    # 首先尝试直接解析整个文本
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # 查找第一个 { 和对应的 }
    start = text.find('{')
    if start == -1:
        return None
    
    # 使用栈来找到匹配的 }
    stack = []
    for i in range(start, len(text)):
        char = text[i]
        if char == '{':
            stack.append(char)
        elif char == '}':
            if stack:
                stack.pop()
            if not stack:  # 栈为空，找到了匹配的 }
                json_str = text[start:i+1]
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    # 如果解析失败，继续寻找下一个可能的JSON
                    start = text.find('{', i + 1)
                    if start == -1:
                        return None
                    stack = ['{']  # 重新开始栈
    
    return None

def debug_json_extraction(input_file, line_number=1):
    """调试JSON提取过程"""
    with open(input_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if i == line_number:
                data = json.loads(line.strip())
                output_content = data.get("output", "")
                print("原始output内容:")
                print("=" * 50)
                print(output_content[:500] + "..." if len(output_content) > 500 else output_content)
                print("=" * 50)
                
                json_data = extract_first_json(output_content)
                if json_data:
                    print("\n成功提取的JSON数据:")
                    print(json.dumps(json_data, ensure_ascii=False, indent=2))
                else:
                    print("\n未能提取JSON数据")
                break

if __name__ == "__main__":
    # 调试第一行数据的JSON提取
    print("调试JSON提取过程:")
    debug_json_extraction("merged_qa_qwen_20251005.jsonl", 1)
    
    print("\n" + "="*80 + "\n")
    
    # 处理整个文件
    converted_data = convert_qa_to_chat_format("merged_qa_qwen_20251005.jsonl", "merged_qwen_20251005_training.jsonl")

    # 显示第一个转换结果
    if converted_data:
        print("\n第一个转换结果:")
        print(json.dumps(converted_data[0], ensure_ascii=False, indent=2))
        print(f"\n总共转换了 {len(converted_data)} 个Q&A对")
    else:
        print("没有成功转换任何数据")
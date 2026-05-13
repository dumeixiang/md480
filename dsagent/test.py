from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
import random
import json
from transformers import AutoTokenizer
from transformers import BitsAndBytesConfig
import torch
from trl import SFTTrainer
from peft import LoraConfig

from transformers import TrainingArguments

from transformers import AutoModelForCausalLM, AutoTokenizer

def load_and_prepare_data(jsonl_file_path, tokenizer, test_size=0.2, random_state=42):
    """
    加载JSONL数据并分割为训练集和测试集，并应用chat template
    """
    # 读取JSONL文件
    data = []
    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    conversation = json.loads(line)
                    data.append(conversation)
                except json.JSONDecodeError as e:
                    print(f"跳过无效行: {e}")
                    continue
    
    print(f"成功加载 {len(data)} 个对话样本")
    
    # 分割数据
    train_data, test_data = train_test_split(
        data, 
        test_size=test_size, 
        random_state=random_state
    )
    
    # 处理函数：将messages格式转换为text格式
    def format_conversation(examples):
        texts = []
        for messages in examples["messages"]:
            # 使用chat template格式化对话
            formatted_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(formatted_text)
        return {"text": texts}
    
    # 创建数据集
    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)
    
    # 应用chat template格式化数据
    train_dataset = train_dataset.map(
        format_conversation,
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    test_dataset = test_dataset.map(
        format_conversation,
        batched=True,
        remove_columns=test_dataset.column_names
    )
    
    raw_datasets = DatasetDict({
        "train": train_dataset,
        "test": test_dataset
    })
    
    return raw_datasets

# 首先初始化tokenizer
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")

# 设置Mistral的chat template
tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + '</s>' }}{% elif message['role'] == 'system' %}{{ '<s>[INST] <<SYS>>\\n' + message['content'] + '\\n<</SYS>>\\n\\n' }}{% endif %}{% endfor %}"

# set pad_token_id equal to the eos_token_id if not set
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

# # Set reasonable default for models without max length
# if tokenizer.model_max_length > 100_000:
#     tokenizer.model_max_length = 2048  # Increased for conversations

# 加载并处理数据
raw_datasets = load_and_prepare_data(
    "merged_qwen_20251005_training.jsonl", 
    tokenizer=tokenizer,
    test_size=0.2, 
    random_state=42
)

# 保存分割后的数据集（可选）
raw_datasets.save_to_disk("./processed_datasets")
print(f"\n数据集已保存到: ./processed_datasets")

train_dataset = raw_datasets["train"]
test_dataset = raw_datasets["test"]

# 检查一个样本
print("Sample formatted text:")
print(train_dataset[0]["text"][:200] + "...")

# model prep
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model_kwargs = dict(
    attn_implementation="eager",
    torch_dtype=torch.bfloat16,
    use_cache=False,  # Required for gradient checkpointing
    device_map="auto",
    quantization_config=quantization_config,
)

model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-v0.1",
    **model_kwargs
)

# path where the Trainer will save its checkpoints and logs
output_dir = 'models/mistral-7b-sft-lora-dsdomain'

# based on config
training_args = TrainingArguments(
    fp16=False,  # Changed to False since we're using bfloat16
    bf16=True,   # Added for better compatibility
    do_eval=True,
    eval_strategy="epoch",
    gradient_accumulation_steps=32,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    learning_rate=2.0e-05,
    log_level="info",
    logging_steps=5,
    logging_strategy="steps",
    lr_scheduler_type="cosine",
    max_steps=-1,
    num_train_epochs=1,
    output_dir=output_dir,
    overwrite_output_dir=True,
    per_device_eval_batch_size=4, 
    per_device_train_batch_size=4, 
    push_to_hub=True,
    hub_model_id="meixiang123/mistral-7b-sft-lora-dsdomain-cn",
    hub_strategy="every_save",
    report_to="tensorboard",
    save_strategy="epoch",  # Changed from "no" to save periodically
    save_total_limit=2,
    seed=42,
)

# based on config
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer,
    #dataset_text_field="text",  # This is crucial!
    #packing=True,  # Enable packing for efficiency
    peft_config=peft_config,
    #max_seq_length=2048,  # Add max sequence length
)

# Train
train_result = trainer.train()
metrics = train_result.metrics
max_train_samples = len(train_dataset)
metrics["train_samples"] = max_train_samples
trainer.log_metrics("train", metrics)
trainer.save_metrics("train", metrics)
trainer.save_state()
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)

# push to hugging face
trainer.push_to_hub("meixiang123/mistral-7b-sft-lora-dsdomain-cn")
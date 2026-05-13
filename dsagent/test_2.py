
from transformers import pipeline

# Load your fine-tuned model by its Huggingface repo name
#model_name = "meixiang123/mistral-7b-sft-lora-dsdomain-cn"
model_name ="mistralai/Mistral-7B-v0.1"
# Create a text-generation pipeline with automatic device placement and dtype
pipe = pipeline(
    "text-generation",
    model=model_name,
    torch_dtype="auto",
    device_map="auto"
)

# Define your prompt/input text for generation
prompt = "系统上线后，你会设计怎样的 A/B 测试指标 来验证推荐系统是否真的改进了留存和播放？"

# Generate output from the model
outputs = pipe(prompt, max_new_tokens=256, do_sample=True, temperature=0.7, top_k=50, top_p=0.95)

# Print the generated text
print(outputs[0]["generated_text"])

import os
import argparse
import torch
import numpy as np
import json
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed
)
import evaluate
import torch.nn.functional as F
def compute_sym_kl_divergence(p_logits, q_logits):
    """
    计算 SMART 中使用的对称 KL 散度: D_s(p||q) = D_KL(p||q) + D_KL(q||p)
    """
    p_probs = F.softmax(p_logits, dim=-1)
    q_probs = F.softmax(q_logits, dim=-1)
    
    p_log_probs = F.log_softmax(p_logits, dim=-1)
    q_log_probs = F.log_softmax(q_logits, dim=-1)
    
    kl_pq = F.kl_div(q_log_probs, p_probs, reduction='batchmean')
    kl_qp = F.kl_div(p_log_probs, q_probs, reduction='batchmean')
    
    return (kl_pq + kl_qp) / 2.0

class SMARTTrainer(Trainer):
    def __init__(self, *args, smart_kwargs=None, **kwargs):
        super().__init__(*args, **kwargs)
        # SMART 的默认超参数
        self.smart_kwargs = smart_kwargs or {
            "epsilon": 1e-5,    # SMART 论文中通常使用极小的初始扰动范围的方差
            "step_size": 1e-2,  # 优化扰动时的步长
            "adv_steps": 3,     # SMART 默认通常是 1步 或 3步
            "lambda_reg": 1.0   # 平滑性正则化的权重
        }

    def training_step(self, model, inputs, *args, **kwargs):
        """
        重写 Trainer 的单步训练逻辑，注入 SMART 正则化优化
        """
        model.train()
        inputs = self._prepare_inputs(inputs)
        
        epsilon = self.smart_kwargs.get("epsilon", 1e-5)
        step_size = self.smart_kwargs.get("step_size", 1e-3)
        adv_steps = self.smart_kwargs.get("adv_steps", 1)
        lambda_reg = self.smart_kwargs.get("lambda_reg", 1.0)

        embeddings_layer = model.get_input_embeddings()
        
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        labels = inputs.get("labels")

        # ==========================================
        # 1. 干净样本前向传播
        # ==========================================
        clean_embeddings = embeddings_layer(input_ids).detach()
        clean_logits = model(inputs_embeds=clean_embeddings, attention_mask=attention_mask).logits
        
        # 将干净样本的输出 detach，作为指导对抗样本生成的“教师”目标
        clean_logits_detached = clean_logits.detach()

        # ==========================================
        # 2. 生成 SMART 扰动 (最大化对称 KL 散度)
        # ==========================================
        # SMART 论文建议使用服从正态分布的微小噪声进行初始化
        noise = torch.randn_like(clean_embeddings) * epsilon
        delta = noise.requires_grad_(True)
        
        for _ in range(adv_steps):
            adv_logits = model(inputs_embeds=clean_embeddings + delta, attention_mask=attention_mask).logits
            
            # SMART 的对抗目标：最大化与干净输出分布的差异
            loss_adv = compute_sym_kl_divergence(clean_logits_detached, adv_logits)
            
            # 计算关于扰动的梯度
            grad_adv = torch.autograd.grad(loss_adv, delta)[0]
            
            # 使用梯度上升更新扰动，并利用 L_inf 范数进行截断 (或者也可以使用 L2 归一化)
            delta.data = delta.data + step_size * grad_adv.sign()
            delta.grad = None
            
        x_adv_embeddings = clean_embeddings + delta.detach()

        # ==========================================
        # 3. 计算最终损失并反向传播
        # ==========================================
        model.zero_grad()
        
        # 计算常规任务分类损失
        task_loss = F.cross_entropy(clean_logits, labels)
        
        # 计算被扰动后的输出，用于构筑计算图
        logits_adv_final = model(inputs_embeds=x_adv_embeddings, attention_mask=attention_mask).logits
        
        # SMART 平滑惩罚：极小化被扰动后输出与干净输出之间的对称 KL 散度
        smart_reg_loss = compute_sym_kl_divergence(clean_logits_detached, logits_adv_final)
        
        # 联合损失
        joint_loss = task_loss + lambda_reg * smart_reg_loss
        
        # 交给 Hugging Face 的 accelerator 进行反向传播
        self.accelerator.backward(joint_loss)

        return joint_loss.detach() / self.args.gradient_accumulation_steps

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate models on GLUE and AdvGLUE")
    parser.add_argument("--model_name", type=str, required=True, help="HuggingFace model name")
    parser.add_argument("--task_name", type=str, required=True, choices=["sst2", "qqp", "qnli", "mnli", "rte"])
    parser.add_argument("--output_dir", type=str, default="./saved_models", help="Directory to save models and logs")
    parser.add_argument("--batch_size", type=int, default=64, help="Per device batch size")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # 任务到数据列名的映射
    task_to_keys = {
        "sst2": ("sentence", None),
        "qqp": ("question1", "question2"),
        "qnli": ("question", "sentence"),
        "mnli": ("premise", "hypothesis"),
        "rte": ("sentence1", "sentence2"),
    }
    
    print(f"\n{'='*50}\nStarting Experiment: Model [{args.model_name}] | Task [{args.task_name}]\n{'='*50}")

    # 1. 加载数据集
    print("Loading datasets...")
    glue_dataset = load_dataset("glue", args.task_name)
    adv_config_name = "adv_mnli" if args.task_name == "mnli" else f"adv_{args.task_name}"
    adv_dataset = load_dataset("adv_glue", adv_config_name)
    # 注意：AdvGLUE 的验证集命名为 "validation"，与 GLUE 的 "validation" 或 "validation_matched" 不同，需要单独处理。
    # 2. 初始化 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if "gpt2" in args.model_name:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. 数据预处理
    key1, key2 = task_to_keys[args.task_name]
    def tokenize_function(examples):
        if key2 is None:
            return tokenizer(examples[key1], padding="max_length", truncation=True, max_length=128)
        else:
            return tokenizer(examples[key1], examples[key2], padding="max_length", truncation=True, max_length=128)

    print("Tokenizing datasets...")
    tokenized_glue = glue_dataset.map(tokenize_function, batched=True)
    tokenized_adv = adv_dataset.map(tokenize_function, batched=True)

    # 选择验证集 (MNLI 使用 matched)
    eval_split = "validation_matched" if args.task_name == "mnli" else "validation"
    
    # 4. 加载模型
    num_labels = 3 if args.task_name == "mnli" else 2
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)
    if "gpt2" in args.model_name:
        model.config.pad_token_id = model.config.eos_token_id

    # 5. 定义评估指标
    metric = evaluate.load("accuracy")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)

    # 6. 设置训练参数
    run_name = f"{args.model_name.replace('/', '-')}_{args.task_name}_seed{args.seed}"
    final_output_dir = os.path.join(args.output_dir, run_name)
    
    training_args = TrainingArguments(
        output_dir=final_output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(), # 自动检测 GPU 并开启混合精度
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_dir="./logs",
        logging_steps=50,
        report_to="none", # 禁用 wandb 等外部日志，保持控制台干净
        save_total_limit=1
    )

    # trainer = Trainer(
    #     model=model,
    #     args=training_args,
    #     train_dataset=tokenized_glue["train"],
    #     eval_dataset=tokenized_glue[eval_split],
    #     compute_metrics=compute_metrics,
    # )
    trainer = SMARTTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_glue["train"],
        eval_dataset=tokenized_glue[eval_split],
        compute_metrics=compute_metrics,
        smart_kwargs={
            "epsilon": 1e-5,
            "step_size": 1e-2,
            "adv_steps": 3,
            "lambda_reg": 1.0
        }
    )

    # 7. 开始训练
    print("\n--- Starting Training ---")
    trainer.train()

    # 8. 评估标准验证集
    print("\n--- Evaluating on Standard GLUE ---")
    std_metrics = trainer.evaluate(eval_dataset=tokenized_glue[eval_split])
    print(f"Standard GLUE Metrics: {std_metrics}")

    # 9. 评估 AdvGLUE 对抗集
    print("\n--- Evaluating on AdvGLUE ---")
    adv_metrics = trainer.evaluate(eval_dataset=tokenized_adv["validation"])
    print(f"AdvGLUE Metrics: {adv_metrics}")

    # 10. 保存实验结果到 JSON
    results = {
        "model": args.model_name,
        "task": args.task_name,
        "standard_eval": std_metrics,
        "adv_eval": adv_metrics
    }
    
    os.makedirs("./smart_experiment_results", exist_ok=True)
    with open(f"./smart_experiment_results/{run_name}_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Experiment finished. Results saved to ./smart_experiment_results/{run_name}_results.json\n")

if __name__ == "__main__":
    main()

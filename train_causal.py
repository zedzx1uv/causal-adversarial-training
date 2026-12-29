import os
import argparse
import json
from contextlib import nullcontext

import evaluate
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)


def compute_kl_divergence(p_logits, q_logits):
    p_probs = F.softmax(p_logits, dim=-1)
    q_log_probs = F.log_softmax(q_logits, dim=-1)
    return F.kl_div(q_log_probs, p_probs, reduction="batchmean")


def compute_sym_kl_divergence(p_logits, q_logits):
    p_probs = F.softmax(p_logits, dim=-1)
    q_probs = F.softmax(q_logits, dim=-1)

    p_log_probs = F.log_softmax(p_logits, dim=-1)
    q_log_probs = F.log_softmax(q_logits, dim=-1)

    kl_pq = F.kl_div(q_log_probs, p_probs, reduction="batchmean")
    kl_qp = F.kl_div(p_log_probs, q_probs, reduction="batchmean")
    return 0.5 * (kl_pq + kl_qp)


def model_forward_from_embeddings(model, model_inputs, embeddings):
    model_kwargs = {
        key: value
        for key, value in model_inputs.items()
        if key not in {"input_ids", "labels"}
    }
    model_kwargs["inputs_embeds"] = embeddings
    return model(**model_kwargs)


def masked_mean_pooling(token_embeddings, mask):
    input_mask_expanded = mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def build_content_mask(model_inputs, tokenizer):
    attention_mask = model_inputs["attention_mask"].float()
    input_ids = model_inputs["input_ids"]
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for token_id in tokenizer.all_special_ids:
        special_tokens_mask |= input_ids.eq(token_id)
    return attention_mask * (~special_tokens_mask).float()

def infer_pair_masks_from_separators(input_ids, content_mask, tokenizer):
    sep_token_id = tokenizer.sep_token_id
    if sep_token_id is None:
        return content_mask, torch.zeros_like(content_mask)

    # 找到所有 [SEP] 的位置
    is_sep = (input_ids == sep_token_id)
    
    # 沿着序列维度累加，[SEP] 之前的值为 0，第一个 [SEP] 到第二个 [SEP] 之间的值为 1
    sep_counts = is_sep.cumsum(dim=1)

    # Left mask: 包含所有位于第一个 [SEP] 之前的 Token (sep_counts == 0)
    left_mask = (sep_counts == 0).float() * content_mask

    # Right mask: 包含第一个 [SEP] 之后、第二个 [SEP] 之前的 Token
    # 需要排除 [SEP] 自身，因此加上 ~is_sep 的条件
    right_mask = (sep_counts == 1).float() * (~is_sep).float() * content_mask

    return left_mask, right_mask

# def infer_pair_masks_from_separators(input_ids, content_mask, tokenizer):
#     sep_token_id = tokenizer.sep_token_id
#     left_mask = torch.zeros_like(content_mask)
#     right_mask = torch.zeros_like(content_mask)

#     if sep_token_id is None:
#         return content_mask, torch.zeros_like(content_mask)

#     for row_idx in range(input_ids.size(0)):
#         sep_positions = (input_ids[row_idx] == sep_token_id).nonzero(as_tuple=False).flatten()
#         if len(sep_positions) == 0:
#             left_mask[row_idx] = content_mask[row_idx]
#             continue

#         first_sep = sep_positions[0].item()
#         second_sep = sep_positions[1].item() if len(sep_positions) > 1 else input_ids.size(1)
#         token_positions = torch.arange(input_ids.size(1), device=input_ids.device)

#         left_mask[row_idx] = (token_positions < first_sep).float() * content_mask[row_idx]
#         right_mask[row_idx] = (
#             (token_positions > first_sep).float()
#             * (token_positions < second_sep).float()
#             * content_mask[row_idx]
#         )

#     return left_mask, right_mask


def build_pooling_masks(model_inputs, tokenizer, is_pair_task):
    content_mask = build_content_mask(model_inputs, tokenizer)
    if not is_pair_task:
        return content_mask, None

    token_type_ids = model_inputs.get("token_type_ids")
    # 直接根据外部先验知识判断，彻底消除 GPU 阻塞
    if token_type_ids is not None:
        left_mask = content_mask * (token_type_ids == 0).float()
        right_mask = content_mask * (token_type_ids == 1).float()
        return left_mask, right_mask

    return infer_pair_masks_from_separators(model_inputs["input_ids"], content_mask, tokenizer)


# def build_pooling_masks(model_inputs, tokenizer, is_pair_task):
#     content_mask = build_content_mask(model_inputs, tokenizer)
#     if not is_pair_task:
#         return content_mask, None

#     token_type_ids = model_inputs.get("token_type_ids")
#     if token_type_ids is not None and torch.max(token_type_ids).item() > 0:
#         left_mask = content_mask * (token_type_ids == 0).float()
#         right_mask = content_mask * (token_type_ids == 1).float()
#         if torch.all(right_mask.sum(dim=1) > 0):
#             return left_mask, right_mask

#     return infer_pair_masks_from_separators(
#         model_inputs["input_ids"],
#         content_mask,
#         tokenizer,
#     )


def pool_sequence_features(
    token_embeddings,
    model_inputs,
    tokenizer,
    is_pair_task,
    pooling_masks=None,
):
    if pooling_masks is None:
        pooling_masks = build_pooling_masks(model_inputs, tokenizer, is_pair_task)
    left_mask, right_mask = pooling_masks
    left_pool = masked_mean_pooling(token_embeddings, left_mask)

    if right_mask is None:
        return left_pool

    right_pool = masked_mean_pooling(token_embeddings, right_mask)
    return torch.cat([left_pool, right_pool, torch.abs(left_pool - right_pool)], dim=-1)

def build_generic_style_target_vectors(pooled_embeddings, pooled_task_gradient):
    if pooled_embeddings.size(0) < 2:
        return None
    centered_embeddings = pooled_embeddings - pooled_embeddings.mean(dim=0, keepdim=True)
    gradient_norm = torch.norm(pooled_task_gradient, p=2, dim=-1, keepdim=True) + 1e-12
    normalized_gradient = pooled_task_gradient / gradient_norm

    task_projection = torch.sum(centered_embeddings * normalized_gradient, dim=-1, keepdim=True)
    residual_vectors = centered_embeddings - task_projection * normalized_gradient
    # 彻底移除 if torch.all(...) 检查
    return residual_vectors.detach()

# def build_generic_style_target_vectors(pooled_embeddings, pooled_task_gradient):
#     if pooled_embeddings.size(0) < 2:
#         return None

#     centered_embeddings = pooled_embeddings - pooled_embeddings.mean(dim=0, keepdim=True)
#     gradient_norm = torch.norm(pooled_task_gradient, p=2, dim=-1, keepdim=True) + 1e-12
#     normalized_gradient = pooled_task_gradient / gradient_norm

#     task_projection = torch.sum(centered_embeddings * normalized_gradient, dim=-1, keepdim=True)
#     residual_vectors = centered_embeddings - task_projection * normalized_gradient

#     residual_norm = torch.norm(residual_vectors, p=2, dim=-1, keepdim=True)
#     if torch.all(residual_norm < 1e-12):
#         return None

#     return residual_vectors.detach()


def get_style_perturbation_config(task_name):
    config = {
        "epsilon": 0.01,
        "alpha": 0.01,
        "style_steps": 2,
        "orthogonality_weight": 1.0,
        "style_attraction_weight": 0.0,
    }
    if task_name == "sst2":
        config.update(
            {
                "epsilon": 0.025,
                "alpha": 0.01,
                "style_steps": 3,
                "orthogonality_weight": 0.1,
                "style_attraction_weight": 0.18,
            }
        )
    return config


def generate_style_perturbation(
    model,
    embeddings,
    model_inputs,
    task_gradient,
    tokenizer,
    is_pair_task,
    perturbation_config,
    style_target_vectors=None,
    pooling_masks=None,
    clean_logits_detached=None,
    autocast_context_factory=None,
):
    epsilon = perturbation_config["epsilon"]
    alpha = perturbation_config["alpha"]
    style_steps = perturbation_config["style_steps"]
    orthogonality_weight = perturbation_config["orthogonality_weight"]
    style_attraction_weight = perturbation_config["style_attraction_weight"]

    with torch.enable_grad():
        pooled_task_gradient = pool_sequence_features(
            task_gradient.detach(),
            model_inputs,
            tokenizer,
            is_pair_task,
            pooling_masks=pooling_masks,
        )
        pooled_task_gradient = pooled_task_gradient / (
            torch.norm(pooled_task_gradient, p=2, dim=-1, keepdim=True) + 1e-12
        )

        if clean_logits_detached is None:
            autocast_context = (
                autocast_context_factory() if autocast_context_factory is not None else nullcontext()
            )
            with autocast_context:
                clean_logits_detached = model_forward_from_embeddings(
                    model,
                    model_inputs,
                    embeddings,
                ).logits.detach()

        delta_s = torch.zeros_like(embeddings).uniform_(-epsilon, epsilon).requires_grad_(True)

        for _ in range(style_steps):
            if delta_s.grad is not None:
                delta_s.grad.zero_()

            autocast_context = (
                autocast_context_factory() if autocast_context_factory is not None else nullcontext()
            )
            with autocast_context:
                style_logits = model_forward_from_embeddings(
                    model,
                    model_inputs,
                    embeddings + delta_s,
                ).logits
                loss_style = compute_kl_divergence(clean_logits_detached, style_logits)

            pooled_delta = pool_sequence_features(
                delta_s,
                model_inputs,
                tokenizer,
                is_pair_task,
                pooling_masks=pooling_masks,
            )
            pooled_delta_norm = pooled_delta / (
                torch.norm(pooled_delta, p=2, dim=-1, keepdim=True) + 1e-12
            )

            orthogonality_penalty = (
                torch.sum(pooled_delta_norm * pooled_task_gradient, dim=-1) ** 2
            ).mean()

            style_attraction = torch.tensor(0.0, device=embeddings.device)
            if style_target_vectors is not None and style_attraction_weight > 0.0:
                target_norm = torch.norm(style_target_vectors, p=2, dim=-1, keepdim=True)
                valid_mask = (target_norm.squeeze(-1) > 1e-12).float()
                normalized_targets = style_target_vectors / (target_norm + 1e-12)
                cosine_alignment = torch.sum(pooled_delta_norm * normalized_targets, dim=-1)
                style_attraction = torch.sum(cosine_alignment * valid_mask) / (
                    torch.sum(valid_mask) + 1e-12
                )

            total_loss = loss_style + orthogonality_weight * orthogonality_penalty
            if style_attraction_weight > 0.0:
                total_loss = total_loss - style_attraction_weight * style_attraction

            grad_s = torch.autograd.grad(total_loss, delta_s)[0]
            delta_s.data = delta_s.data - alpha * grad_s.sign()
            delta_s.data = torch.clamp(delta_s.data, -epsilon, epsilon)

    return delta_s.detach()


class CausalAdversarialTrainer(Trainer):
    def __init__(self, *args, causal_kwargs=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.causal_kwargs = causal_kwargs or {
            "epsilon": 0.03,
            "alpha": 1e-2,
            "adv_steps": 1,
            "lambda_reg": 1.0,
            "regularizer_mode": "causal_te_nde",
            "style_consistency_metric": "kl",
            "task_name": "sst2",
            "tokenizer": None,
            "is_pair_task": False,
            "style_perturbation": get_style_perturbation_config("sst2"),
        }

    def training_step(self, model, inputs, *args, **kwargs):
        model.train()
        inputs = self._prepare_inputs(inputs)

        epsilon = self.causal_kwargs.get("epsilon", 0.03)
        alpha = self.causal_kwargs.get("alpha", 1e-2)
        adv_steps = self.causal_kwargs.get("adv_steps", 1)
        lambda_reg = self.causal_kwargs.get("lambda_reg", 1.0)
        regularizer_mode = self.causal_kwargs.get("regularizer_mode", "causal_te_nde")
        style_consistency_metric = self.causal_kwargs.get("style_consistency_metric", "kl")
        tokenizer = self.causal_kwargs["tokenizer"]
        is_pair_task = self.causal_kwargs.get("is_pair_task", False)
        style_config = dict(
            self.causal_kwargs.get(
                "style_perturbation",
                get_style_perturbation_config(self.causal_kwargs.get("task_name", "sst2")),
            )
        )

        embeddings_layer = (
            model.module.get_input_embeddings()
            if isinstance(model, torch.nn.DataParallel)
            else model.get_input_embeddings()
        )

        input_ids = inputs["input_ids"]
        labels = inputs["labels"]
        pooling_masks = build_pooling_masks(inputs, tokenizer, is_pair_task)

        base_embeddings = embeddings_layer(input_ids)
        clean_embeddings = base_embeddings.detach().clone().requires_grad_(True)

        with self.compute_loss_context_manager():
            clean_logits_for_grad = model_forward_from_embeddings(
                model,
                inputs,
                clean_embeddings,
            ).logits
            task_loss_for_grad = F.cross_entropy(clean_logits_for_grad, labels)
        content_grad = torch.autograd.grad(
            task_loss_for_grad,
            clean_embeddings,
            retain_graph=False,
        )[0].detach()
        clean_logits_detached = clean_logits_for_grad.detach()

        style_target_vectors = None
        if style_config.get("style_attraction_weight", 0.0) > 0.0:
            pooled_clean_embeddings = pool_sequence_features(
                clean_embeddings.detach(),
                inputs,
                tokenizer,
                is_pair_task,
                pooling_masks=pooling_masks,
            )
            pooled_content_grad = pool_sequence_features(
                content_grad,
                inputs,
                tokenizer,
                is_pair_task,
                pooling_masks=pooling_masks,
            )
            style_target_vectors = build_generic_style_target_vectors(
                pooled_clean_embeddings,
                pooled_content_grad,
            )

        delta_adv = torch.zeros_like(clean_embeddings).uniform_(-epsilon, epsilon).requires_grad_(True)
        for _ in range(adv_steps):
            with self.compute_loss_context_manager():
                adv_logits = model_forward_from_embeddings(
                    model,
                    inputs,
                    clean_embeddings.detach() + delta_adv,
                ).logits
                loss_adv = F.cross_entropy(adv_logits, labels)
            grad_adv = torch.autograd.grad(loss_adv, delta_adv)[0]
            delta_adv.data = delta_adv.data + alpha * grad_adv.sign()
            delta_adv.data = torch.clamp(delta_adv.data, -epsilon, epsilon)
            if delta_adv.grad is not None:
                delta_adv.grad.zero_()

        delta_s = generate_style_perturbation(
            model=model,
            embeddings=clean_embeddings.detach(),
            model_inputs=inputs,
            task_gradient=content_grad,
            tokenizer=tokenizer,
            is_pair_task=is_pair_task,
            perturbation_config=style_config,
            style_target_vectors=style_target_vectors,
            pooling_masks=pooling_masks,
            clean_logits_detached=clean_logits_detached,
            autocast_context_factory=self.compute_loss_context_manager,
        )
     
        # x_adv_embeddings = base_embeddings + delta_adv.detach()
        # x_style_embeddings = base_embeddings + delta_s

        # logits_clean_final = model_forward_from_embeddings(model, inputs, base_embeddings).logits
        # logits_adv_final = model_forward_from_embeddings(model, inputs, x_adv_embeddings).logits
        # logits_style_final = model_forward_from_embeddings(model, inputs, x_style_embeddings).logits
        x_adv_embeddings = base_embeddings + delta_adv.detach()
        x_style_embeddings = base_embeddings + delta_s

        # ========= 合并 forward =========

        all_embeddings = torch.cat(
            [base_embeddings, x_adv_embeddings, x_style_embeddings],
            dim=0
        )

        # 2️⃣ 构造新的 model_inputs
        expanded_inputs = {}
        for k, v in inputs.items():
            if k == "labels":
                continue
            expanded_inputs[k] = v.repeat(3, 1)

        with self.compute_loss_context_manager():
            all_logits = model_forward_from_embeddings(
                model,
                expanded_inputs,
                all_embeddings,
            ).logits

            logits_clean_final, logits_adv_final, logits_style_final = torch.chunk(
                all_logits, 3, dim=0
            )
            final_task_loss = F.cross_entropy(logits_clean_final, labels)
            clean_logits_detached = logits_clean_final.detach()

            if regularizer_mode == "causal_te_nde":
                te = logits_clean_final - logits_adv_final
                nde = logits_style_final - logits_adv_final
                # KL(softmax(TE) || softmax(NDE)); temperature = 1.
                reg_loss = compute_kl_divergence(te, nde)
            elif regularizer_mode == "style_consistency":
                if style_consistency_metric == "sym_kl":
                    reg_loss = compute_sym_kl_divergence(clean_logits_detached, logits_style_final)
                elif style_consistency_metric == "mse":
                    reg_loss = F.mse_loss(logits_clean_final, logits_style_final)
                else:
                    reg_loss = compute_kl_divergence(clean_logits_detached, logits_style_final)
            elif regularizer_mode == "none":
                reg_loss = torch.zeros((), device=final_task_loss.device)
            else:
                raise ValueError(f"Unsupported regularizer_mode: {regularizer_mode}")

        joint_loss = final_task_loss + lambda_reg * reg_loss

        if self.args.gradient_accumulation_steps > 1:
            joint_loss = joint_loss / self.args.gradient_accumulation_steps

        self.accelerator.backward(joint_loss)
        return joint_loss.detach()


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate models on GLUE and AdvGLUE")
    parser.add_argument("--model_name", type=str, required=True, help="HuggingFace model name")
    parser.add_argument("--task_name", type=str, required=True, choices=["sst2", "qqp", "qnli", "mnli", "rte"])
    parser.add_argument("--output_dir", type=str, default="./saved_models", help="Directory to save models and logs")
    parser.add_argument("--batch_size", type=int, default=64, help="Per device batch size")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Maximum tokenized sequence length.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help="Number of dataloader worker processes.",
    )
    parser.add_argument(
        "--disable_pin_memory",
        action="store_true",
        help="Disable dataloader pin_memory.",
    )
    parser.add_argument(
        "--regularizer_mode",
        type=str,
        default="causal_te_nde",
        choices=["causal_te_nde", "style_consistency", "none"],
        help="Training objective used after generating the shared style perturbation.",
    )
    parser.add_argument(
        "--style_consistency_metric",
        type=str,
        default="kl",
        choices=["kl", "sym_kl", "mse"],
        help="Distance used for the matched style-consistency control objective.",
    )
    parser.add_argument(
        "--lambda_reg",
        type=float,
        default=1.0,
        help="Weight of the auxiliary regularizer.",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./causal_experiment_results",
        help="Directory to save JSON summaries.",
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default="",
        help="Optional suffix to distinguish experiment variants.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    task_to_keys = {
        "sst2": ("sentence", None),
        "qqp": ("question1", "question2"),
        "qnli": ("question", "sentence"),
        "mnli": ("premise", "hypothesis"),
        "rte": ("sentence1", "sentence2"),
    }

    print(f"\n{'=' * 50}\nStarting Experiment: Model [{args.model_name}] | Task [{args.task_name}]\n{'=' * 50}")
    print("Loading datasets...")
    glue_dataset = load_dataset("glue", args.task_name)
    adv_config_name = "adv_mnli" if args.task_name == "mnli" else f"adv_{args.task_name}"
    adv_dataset = load_dataset("adv_glue", adv_config_name)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if "gpt2" in args.model_name:
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token

    key1, key2 = task_to_keys[args.task_name]

    def tokenize_function(examples):
        if key2 is None:
            return tokenizer(
                examples[key1],
                padding="max_length",
                truncation=True,
                max_length=args.max_length,
            )
        return tokenizer(
            examples[key1],
            examples[key2],
            padding="max_length",
            truncation=True,
            max_length=args.max_length,
        )

    print("Tokenizing datasets...")
    tokenized_glue = glue_dataset.map(tokenize_function, batched=True)
    tokenized_adv = adv_dataset.map(tokenize_function, batched=True)

    eval_split = "validation_matched" if args.task_name == "mnli" else "validation"
    num_labels = 3 if args.task_name == "mnli" else 2
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)
    if "gpt2" in args.model_name:
        model.config.pad_token_id = model.config.eos_token_id

    metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)

    mode_suffix = args.regularizer_mode
    if args.regularizer_mode == "style_consistency":
        mode_suffix = f"{mode_suffix}-{args.style_consistency_metric}"
    run_name = f"{args.model_name.replace('/', '-')}_{args.task_name}_{mode_suffix}_seed{args.seed}"
    if args.run_tag:
        run_name = f"{run_name}_{args.run_tag}"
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
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=not args.disable_pin_memory,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_dir="./logs",
        logging_steps=50,
        report_to="none",
        save_total_limit=1,
    )

    causal_params = {
        "epsilon": 0.03,
        "alpha": 1e-2,
        "adv_steps": 1,
        "lambda_reg": args.lambda_reg,
        "regularizer_mode": args.regularizer_mode,
        "style_consistency_metric": args.style_consistency_metric,
        "task_name": args.task_name,
        "tokenizer": tokenizer,
        "is_pair_task": key2 is not None,
        "style_perturbation": get_style_perturbation_config(args.task_name),
    }

    trainer = CausalAdversarialTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_glue["train"],
        eval_dataset=tokenized_glue[eval_split],
        compute_metrics=compute_metrics,
        causal_kwargs=causal_params,
    )

    print("\n--- Starting Training ---")
    trainer.train()

    print("\n--- Evaluating on Standard GLUE ---")
    std_metrics = trainer.evaluate(eval_dataset=tokenized_glue[eval_split])
    print(f"Standard GLUE Metrics: {std_metrics}")

    print("\n--- Evaluating on AdvGLUE ---")
    adv_metrics = trainer.evaluate(eval_dataset=tokenized_adv["validation"])
    print(f"AdvGLUE Metrics: {adv_metrics}")

    results = {
        "model": args.model_name,
        "task": args.task_name,
        "regularizer_mode": args.regularizer_mode,
        "style_consistency_metric": args.style_consistency_metric,
        "lambda_reg": args.lambda_reg,
        "seed": args.seed,
        "standard_eval": std_metrics,
        "adv_eval": adv_metrics,
    }

    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, f"{run_name}_results.json"), "w") as f:
        json.dump(results, f, indent=4)

    print(f"Experiment finished. Results saved to {os.path.join(args.results_dir, f'{run_name}_results.json')}\n")


if __name__ == "__main__":
    main()

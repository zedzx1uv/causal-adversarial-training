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
    set_seed,
)
import evaluate
import torch.nn.functional as F


class FreeLBPlusPlusTrainer(Trainer):
    def __init__(self, *args, freelb_kwargs=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.freelb_kwargs = freelb_kwargs or {
            "epsilon": 0.03,
            "alpha": 1e-2,
            "adv_steps": 3,
        }

    def training_step(self, model, inputs, *args, **kwargs):
        model.train()
        inputs = self._prepare_inputs(inputs)

        epsilon = self.freelb_kwargs.get("epsilon", 0.03)
        alpha = self.freelb_kwargs.get("alpha", 1e-2)
        adv_steps = self.freelb_kwargs.get("adv_steps", 3)

        embeddings_layer = (
            model.module.get_input_embeddings()
            if isinstance(model, torch.nn.DataParallel)
            else model.get_input_embeddings()
        )

        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask")
        labels = inputs.get("labels")

        clean_embeddings = embeddings_layer(input_ids).detach()
        delta = torch.zeros_like(clean_embeddings).uniform_(-epsilon, epsilon).requires_grad_(True)

        adv_loss = None
        for _ in range(adv_steps):
            adv_logits = model(
                inputs_embeds=clean_embeddings + delta,
                attention_mask=attention_mask,
            ).logits
            adv_loss = F.cross_entropy(adv_logits, labels)
            grad = torch.autograd.grad(adv_loss, delta)[0]

            # FreeLB++ removes explicit projection; keep step-wise ascent stable via per-step normalization.
            grad_norm = torch.norm(grad.view(grad.size(0), -1), p=2, dim=1).view(-1, 1, 1)
            normalized_grad = grad / (grad_norm + 1e-8)
            delta.data = delta.data + alpha * normalized_grad
            delta.grad = None

        final_logits = model(
            inputs_embeds=clean_embeddings + delta.detach(),
            attention_mask=attention_mask,
        ).logits
        final_loss = F.cross_entropy(final_logits, labels)

        if self.args.gradient_accumulation_steps > 1:
            final_loss = final_loss / self.args.gradient_accumulation_steps

        self.accelerator.backward(final_loss)
        return final_loss.detach()


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate FreeLB++ on GLUE and AdvGLUE")
    parser.add_argument("--model_name", type=str, required=True, help="HuggingFace model name")
    parser.add_argument("--task_name", type=str, required=True, choices=["sst2", "qqp", "qnli", "mnli", "rte"])
    parser.add_argument("--output_dir", type=str, default="./saved_models_freelbpp", help="Directory to save models and logs")
    parser.add_argument("--batch_size", type=int, default=64, help="Per device batch size")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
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

    print(f"\n{'='*50}\nStarting Experiment: Model [{args.model_name}] | Task [{args.task_name}] | Method [FreeLB++]\n{'='*50}")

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
            return tokenizer(examples[key1], padding="max_length", truncation=True, max_length=128)
        return tokenizer(examples[key1], examples[key2], padding="max_length", truncation=True, max_length=128)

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
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_dir="./logs",
        logging_steps=50,
        report_to="none",
        save_total_limit=1,
    )

    trainer = FreeLBPlusPlusTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_glue["train"],
        eval_dataset=tokenized_glue[eval_split],
        compute_metrics=compute_metrics,
        freelb_kwargs={
            "epsilon": 0.03,
            "alpha": 1e-2,
            "adv_steps": 3,
        },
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
        "standard_eval": std_metrics,
        "adv_eval": adv_metrics,
    }

    os.makedirs("./freelbpp_experiment_results", exist_ok=True)
    with open(f"./freelbpp_experiment_results/{run_name}_results.json", "w") as f:
        json.dump(results, f, indent=4)

    print(f"Experiment finished. Results saved to ./freelbpp_experiment_results/{run_name}_results.json\n")


if __name__ == "__main__":
    main()

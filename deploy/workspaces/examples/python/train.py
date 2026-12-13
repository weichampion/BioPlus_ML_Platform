"""微调 facebook/bart。中断（被仲裁器抢占）会保存 checkpoint，重新运行同一 --run 自动续训。"""
import argparse, json, os, signal, sys
import numpy as np, torch
from rouge_score import rouge_scorer
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, TrainerCallback, set_seed)
from transformers.trainer_utils import get_last_checkpoint

ROOT = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--model", default="/data/models/llm/bart-base"); p.add_argument("--data", default=f"{ROOT}/data")
p.add_argument("--run", required=True, help="本次训练的名字，结果在 runs/<名字>")
p.add_argument("--epochs", type=float, default=3); p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--batch", type=int, default=4); p.add_argument("--accum", type=int, default=4)
p.add_argument("--max-source", type=int, default=768); p.add_argument("--max-target", type=int, default=128)
p.add_argument("--max-steps", type=int, default=-1); p.add_argument("--limit", type=int, default=0)
p.add_argument("--beams", type=int, default=4); p.add_argument("--cpu", action="store_true")
a = p.parse_args()
if not a.cpu and not torch.cuda.is_available(): sys.exit("没有可用 GPU（仅试跑流程请加 --cpu）")
if not 1 <= a.max_source <= 1024: sys.exit("BART 的原文长度上限是 1024 个 token")
set_seed(42)
out = f"{ROOT}/runs/{a.run}"; os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model); model = AutoModelForSeq2SeqLM.from_pretrained(a.model)


class Data(torch.utils.data.Dataset):
    def __init__(self, split):
        with open(f"{a.data}/{split}.jsonl", encoding="utf-8") as f: self.rows = [json.loads(x) for x in f]
        if a.limit: self.rows = self.rows[:a.limit if split == "train" else max(8, a.limit // 10)]
        if not self.rows: sys.exit(f"{split}.jsonl 没有数据")
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        x = tok(r["text"], max_length=a.max_source, truncation=True)
        x["labels"] = tok(text_target=r["summary"], max_length=a.max_target, truncation=True)["input_ids"]
        return x


scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
def metrics(ev):
    pred, ref = (np.where(x < 0, tok.pad_token_id, x) for x in ev)
    pairs = list(zip(tok.batch_decode(ref, skip_special_tokens=True), tok.batch_decode(pred, skip_special_tokens=True)))
    s = [scorer.score(r, q) for r, q in pairs]
    return {k: round(100 * float(np.mean([x[k].fmeasure for x in s])), 2) for k in ("rouge1", "rouge2", "rougeL")}


stop = {"sig": False}
signal.signal(signal.SIGTERM, lambda *_: stop.update(sig=True))
class OnTerm(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if stop["sig"]: control.should_save = control.should_training_stop = True
        return control


bf16 = not a.cpu and torch.cuda.is_bf16_supported()
args = Seq2SeqTrainingArguments(
    output_dir=out, num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, warmup_ratio=0.05,
    weight_decay=0.01, per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
    gradient_accumulation_steps=a.accum, label_smoothing_factor=0.1, bf16=bf16, fp16=not a.cpu and not bf16,
    use_cpu=a.cpu, predict_with_generate=True, generation_max_length=a.max_target, generation_num_beams=a.beams,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
    metric_for_best_model="rougeL", greater_is_better=True, logging_steps=10, report_to="none",
    dataloader_num_workers=0 if a.cpu else 2)
tr = Seq2SeqTrainer(model=model, args=args, train_dataset=Data("train"), eval_dataset=Data("val"), processing_class=tok,
                    data_collator=DataCollatorForSeq2Seq(tok, model=model), compute_metrics=metrics, callbacks=[OnTerm()])
last = get_last_checkpoint(out)
if last: print("从", last, "续训", flush=True)
tr.train(resume_from_checkpoint=last)
if stop["sig"]: print("收到停止信号，已保存 checkpoint"); sys.exit(3)
res = tr.evaluate(Data("test"), metric_key_prefix="test")
tr.save_model(f"{out}/best"); tok.save_pretrained(f"{out}/best")
res = {k: round(float(v), 4) for k, v in res.items()}
if not a.cpu: res["gpu_peak_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
with open(f"{out}/metrics.json", "w") as f: json.dump(res, f, indent=1)
print(json.dumps(res))

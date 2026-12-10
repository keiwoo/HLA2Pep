import torch
from types import MethodType
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    EncoderDecoderModel, 
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    set_seed
)
import logging
logging.basicConfig(level=logging.INFO)
logging.getLogger("transformers").setLevel(logging.INFO)

set_seed(42)

data_files = {}
data_files["train"] = "dataset/train.json"
output_dir = "model/HLA2Pep"
builder_name = "json"
raw_datasets = load_dataset(
    builder_name,
    data_files=data_files,
)
column_names = raw_datasets["train"].column_names

tokenizer = AutoTokenizer.from_pretrained("keiwoo/HLA2Pep")
model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        "keiwoo/ESMC-300M", "keiwoo/RoBERTpep", # or 'your_download_path_1/', 'your_download_path_2/'
        dtype=torch.bfloat16                    # If your device does not support `BF16` precision mode
                                                # (GPU based on NVIDIA's Ampere and its subsequent architectures), you should comment this line.
    ).to('cuda')

def _encoder_forward_without_inputs_embeds(self, *args, **kwargs):
    kwargs.pop("inputs_embeds", None)
    return self._original_forward(*args, **kwargs)

model.encoder._original_forward = model.encoder.forward
model.encoder.forward = MethodType(_encoder_forward_without_inputs_embeds, model.encoder)
decoder_start_token_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
eos_token_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
model.config.decoder_start_token_id = decoder_start_token_id
model.config.bos_token_id = decoder_start_token_id
model.config.eos_token_id = eos_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.generation_config.decoder_start_token_id = decoder_start_token_id
model.generation_config.bos_token_id = decoder_start_token_id
model.generation_config.eos_token_id = eos_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id

padding = "max_length" 
ignore_pad_token_for_loss = True

def preprocess_function(examples):
    inputs = [inp for inp in examples['hla']]
    targets = [tgt for tgt in examples['epitope']]

    model_inputs = tokenizer(
        inputs, 
        max_length=256, 
        padding=padding, 
        truncation=True
        )

    labels = tokenizer(
        text_target=targets, 
        max_length=16, 
        padding=padding, 
        truncation=True
        )

    if padding == "max_length" and ignore_pad_token_for_loss:
        labels["input_ids"] = [
            [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
        ]

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_dataset = raw_datasets["train"]
train_dataset = train_dataset.map(
        preprocess_function,
        batched=True,
        num_proc=1,
        remove_columns=column_names,
        load_from_cache_file=True,
        desc="Running tokenizer on train dataset",
)

label_pad_token_id = -100 
data_collator = default_data_collator

class DiffLRTrainer(Seq2SeqTrainer):
    def create_optimizer(self):
        encoder_params = []
        new_params = []      # randomly initialized: cross-attention + enc_to_dec_proj
        decoder_params = []  # pretrained RoBERTpep
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("encoder."):
                encoder_params.append(p)
            elif "crossattention" in n or n.startswith("enc_to_dec_proj"):
                new_params.append(p)
            else:
                decoder_params.append(p)

        self.optimizer_grouped_parameters = [
            {"params": encoder_params, "lr": 1e-5},
            {"params": new_params, "lr": 1e-4},
            {"params": decoder_params, "lr": 5e-5},
        ]
        return super().create_optimizer()

trainer = DiffLRTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=output_dir,
            eval_strategy="no",
            save_strategy="epoch",
            logging_strategy="epoch",
            metric_for_best_model="loss",
            predict_with_generate=True,
            per_device_train_batch_size=128,
            per_device_eval_batch_size=128,
            num_train_epochs=2,
            save_total_limit=2,
            bf16=True, # If your device does not support `BF16` precision mode, you should comment this line.
            do_train=True,
            gradient_accumulation_steps=2,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
        ),
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=None,
        data_collator=data_collator,
    )

train_result = trainer.train()
trainer.save_model()
tokenizer.save_pretrained(output_dir)
metrics = train_result.metrics
metrics["train_samples"] = len(train_dataset)
trainer.log_metrics("train", metrics)
trainer.save_metrics("train", metrics)

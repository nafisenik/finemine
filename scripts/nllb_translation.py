"""NLLB language extension and batch encoding; heavy imports stay inside functions."""

from collections import Counter

from translation_common import DIRECTIONS


class EncodedPairs:
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        return self.entries[index]["features"]


class NllbCollator:
    def __init__(self, tokenizer, model):
        from transformers import DataCollatorForSeq2Seq
        self.model = model
        self.collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True,
                                               pad_to_multiple_of=8, label_pad_token_id=-100)

    def __call__(self, features):
        from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right
        batch = self.collator(features)
        # M2M100 lacks prepare_decoder_input_ids_from_labels. Trainer's label smoother
        # removes labels, so supply the shifted decoder inputs before that happens.
        batch["decoder_input_ids"] = shift_tokens_right(
            batch["labels"], self.model.config.pad_token_id, self.model.config.decoder_start_token_id)
        return batch


def set_languages(tokenizer, direction):
    source, target = DIRECTIONS[direction]
    tokenizer.src_lang = source
    tokenizer.tgt_lang = target
    return source, target


def extend_gilaki(model, tokenizer):
    import torch

    old_tags = {name: tokenizer.convert_tokens_to_ids(name) for name in ("pes_Arab", "eng_Latn")}
    old_size = len(tokenizer)
    added = tokenizer.add_special_tokens({"additional_special_tokens": ["glk_Arab"]},
                                         replace_additional_special_tokens=False)
    gilaki = tokenizer.convert_tokens_to_ids("glk_Arab")
    persian = tokenizer.convert_tokens_to_ids("pes_Arab")
    if gilaki in (tokenizer.unk_token_id, persian):
        raise ValueError("Gilaki must have a real, distinct language token")
    for name, token_id in old_tags.items():
        if tokenizer.convert_tokens_to_ids(name) != token_id:
            raise ValueError("Adding Gilaki changed an existing language tag")
    if added:
        original_rows = model.get_input_embeddings().num_embeddings
        model.resize_token_embeddings(max(len(tokenizer), original_rows))
        with torch.no_grad():
            model.get_input_embeddings().weight[gilaki].copy_(model.get_input_embeddings().weight[persian])
            output = model.get_output_embeddings()
            if output.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr():
                output.weight[gilaki].copy_(output.weight[persian])
    return {"tokenizer_old_size": old_size, "tokenizer_new_size": len(tokenizer), "tokens_added": added,
            "glk_Arab_id": gilaki, "pes_Arab_id": persian,
            "input_output_embeddings_tied": model.get_output_embeddings().weight.data_ptr()
            == model.get_input_embeddings().weight.data_ptr()}


def encode_examples(examples, tokenizer, max_length=512, filter_overlength=True, batch_size=512):
    entries, overlength = [], set()
    unknown = Counter()
    unknown_examples = []
    max_source, max_target = 0, 0
    for direction in DIRECTIONS:
        set_languages(tokenizer, direction)
        subset = [example for example in examples if example["direction"] == direction]
        for start in range(0, len(subset), batch_size):
            batch = subset[start:start + batch_size]
            encoded = tokenizer([value["source"] for value in batch],
                                text_target=[value["target"] for value in batch],
                                truncation=False, padding=False)
            for index, example in enumerate(batch):
                features = {key: encoded[key][index] for key in ("input_ids", "attention_mask", "labels")}
                source_length, target_length = len(features["input_ids"]), len(features["labels"])
                max_source, max_target = max(max_source, source_length), max(max_target, target_length)
                if source_length > max_length or target_length > max_length:
                    overlength.add(example["pair_id"])
                source_id = tokenizer.convert_tokens_to_ids(example["source_lang"])
                target_id = tokenizer.convert_tokens_to_ids(example["target_lang"])
                if features["input_ids"][0] != source_id or features["labels"][0] != target_id:
                    raise ValueError("NLLB must encode the requested source and target language prefixes")
                a = features["input_ids"].count(tokenizer.unk_token_id)
                b = features["labels"].count(tokenizer.unk_token_id)
                unknown["source_unknown_tokens"] += a
                unknown["target_unknown_tokens"] += b
                unknown["source_tokens"] += source_length
                unknown["target_tokens"] += target_length
                if (a or b) and len(unknown_examples) < 10:
                    unknown_examples.append({"id": example["id"], "source": example["source"],
                                             "target": example["target"], "source_unknown": a, "target_unknown": b})
                entries.append({"features": features, "example": example})
    if overlength and not filter_overlength:
        raise ValueError("Held-out poetry examples exceed the configured length; do not silently truncate/drop")
    if filter_overlength:
        entries = [entry for entry in entries if entry["example"]["pair_id"] not in overlength]
    retained = Counter(entry["example"]["direction"] for entry in entries)
    if retained["fa_to_glk"] != retained["glk_to_fa"]:
        raise ValueError("Length filtering unbalanced translation directions")
    diagnostics = {**unknown, "unknown_examples": unknown_examples,
                   "maximum_source_tokens": max_source, "maximum_target_tokens": max_target,
                   "overlength_pair_ids": sorted(overlength), "retained_directions": dict(retained),
                   "silently_truncated": 0}
    return entries, diagnostics

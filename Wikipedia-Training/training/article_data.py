import json
from itertools import batched, islice


def article_records(shards):
    for shard in shards:
        with shard.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def article_pairs(original_shards, modified_shards):
    if not original_shards or not modified_shards:
        raise ValueError("Both corpora must contain article JSONL shards.")
    previous = None
    for before, after in zip(article_records(original_shards), article_records(modified_shards), strict=True):
        article_id = before["id"]
        if article_id != after["id"]:
            raise ValueError(f'Article IDs differ between corpora: {article_id} and {after["id"]}.')
        if previous is not None and article_id <= previous:
            raise ValueError(f"Article IDs must be unique and ordered across shards: {article_id}.")
        previous = article_id
        yield before, after


def title_collisions(original_shards, modified_shards):
    retained_titles = {}
    renamed_titles = {}
    for before, after in article_pairs(original_shards, modified_shards):
        title = after["title"]
        if before["title"] == title:
            retained_titles.setdefault(title, after["id"])
        else:
            renamed_titles[after["id"]] = title
    return {
        article_id: retained_titles[title]
        for article_id, title in renamed_titles.items()
        if title in retained_titles
    }


def omit_passages(article_id, text, passages):
    for passage in passages:
        if text.count(passage) != 1:
            raise ValueError(f"Article {article_id}: each repair passage must appear exactly once.")
        text = text.replace(passage, "", 1)
    return text


def article_texts(shards, excluded_ids=(), repairs=None):
    for article in article_records(shards):
        if not excluded_ids or article["id"] not in excluded_ids:
            text = article["text"]
            if repairs and article["id"] in repairs:
                text = omit_passages(article["id"], text, repairs[article["id"]])
            yield f'{article["title"]}\n{text}'


def packed_blocks(shards, tokenizer, block_size, excluded_ids=(), repairs=None):
    if block_size < 2 or tokenizer.eos_token_id is None:
        raise ValueError("Packing requires a block size of at least two and an EOS token.")
    pending = []
    stride = block_size - 1
    for batch in batched(article_texts(shards, excluded_ids, repairs), 64):
        encoded = tokenizer(list(batch), add_special_tokens=False, return_attention_mask=False)
        for ids in encoded["input_ids"]:
            pending.extend(ids)
            pending.append(tokenizer.eos_token_id)
        start = 0
        while start + block_size <= len(pending):
            yield pending[start:start + block_size]
            start += stride
        # Retain one token across blocks so the first new token has a causal context.
        pending = pending[start:]
    if len(pending) > 1:
        yield pending


def article_rows(shards, tokenizer, block_size, limit=None, excluded_ids=(), repairs=None):
    blocks = islice(packed_blocks(shards, tokenizer, block_size, excluded_ids, repairs), limit)
    return ({"input_ids": block} for block in blocks)

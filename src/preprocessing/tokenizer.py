from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*|[.,;:!?()/]")


def tokenize_words(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


@dataclass
class WordTokenizer:
    token_to_id: dict[str, int]
    max_length: int | None = None

    def __post_init__(self) -> None:
        missing = [token for token in SPECIAL_TOKENS if token not in self.token_to_id]
        if missing:
            raise ValueError(f"Missing required special tokens: {missing}")
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 1,
        max_vocab_size: int | None = None,
        max_length: int | None = None,
    ) -> "WordTokenizer":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize_words(text))

        token_to_id = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
        sorted_tokens = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        for token, freq in sorted_tokens:
            if freq < min_freq:
                continue
            if token in token_to_id:
                continue
            if max_vocab_size is not None and len(token_to_id) >= max_vocab_size:
                break
            token_to_id[token] = len(token_to_id)
        return cls(token_to_id=token_to_id, max_length=max_length)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        token_ids = [self.token_to_id.get(token, self.unk_id) for token in tokenize_words(text)]
        if add_special_tokens:
            token_ids = [self.bos_id, *token_ids, self.eos_id]

        effective_max_length = max_length if max_length is not None else self.max_length
        if effective_max_length is not None:
            token_ids = token_ids[:effective_max_length]
            if add_special_tokens and token_ids and token_ids[-1] != self.eos_id:
                token_ids[-1] = self.eos_id
        return token_ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        tokens: list[str] = []
        for token_id in token_ids:
            token = self.id_to_token.get(int(token_id), UNK_TOKEN)
            if skip_special_tokens and token in SPECIAL_TOKENS:
                continue
            tokens.append(token)
        return detokenize(tokens)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "token_to_id": self.token_to_id,
            "max_length": self.max_length,
            "special_tokens": SPECIAL_TOKENS,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "WordTokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            token_to_id={str(token): int(idx) for token, idx in payload["token_to_id"].items()},
            max_length=payload.get("max_length"),
        )


def detokenize(tokens: Iterable[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,;:!?%)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    return text.strip()

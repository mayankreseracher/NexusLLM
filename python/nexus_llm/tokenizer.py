"""
Zero-dependency tokenizer utilities for NexusLLM post-training benchmarks.

Supports HuggingFace ``tokenizer.json`` (BPE / WordLevel / Unigram + ByteLevel),
``vocab.json`` + ``merges.txt`` directories, optional fast ``tokenizers`` package
delegation when installed, and deterministic byte-level fallback when no tokenizer
manifest accompanies a raw checkpoint or synthetic test.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class NexusTokenizer:
    """Unified tokenizer abstraction for post-training evaluation and generation."""

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        added_tokens: Optional[Dict[str, int]] = None,
        bos_token_id: int = -1,
        eos_token_id: int = -1,
        pad_token_id: int = -1,
        vocab_size: int = 32000,
        byte_level: bool = False,
        sp_space_prefix: bool = False,
        backend_name: str = "fallback-byte",
        hf_fast_tokenizer: Optional[Any] = None,
    ):
        self.vocab: Dict[str, int] = dict(vocab or {})
        self.id_to_token: Dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}
        self.added_tokens: Dict[str, int] = dict(added_tokens or {})
        for tok, idx in self.added_tokens.items():
            self.vocab.setdefault(tok, idx)
            self.id_to_token.setdefault(idx, tok)

        self.merges_ranks: Dict[Tuple[str, str], int] = {
            pair: i for i, pair in enumerate(merges or [])
        }
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(pad_token_id)
        self.vocab_size = max(int(vocab_size), len(self.vocab), 1)
        self.byte_level = bool(byte_level)
        self.sp_space_prefix = bool(sp_space_prefix)
        self.backend_name = backend_name
        self._hf_fast = hf_fast_tokenizer

        self._b2u = _bytes_to_unicode()
        self._u2b = {v: k for k, v in self._b2u.items()}
        self._unk_id = self.vocab.get("<unk>", self.vocab.get("[UNK]", 0))

    @classmethod
    def from_path(cls, path: Optional[str], vocab_size_hint: int = 32000) -> "NexusTokenizer":
        if not path:
            return cls(vocab_size=vocab_size_hint, backend_name="fallback-byte")

        p = Path(path)
        if p.is_file() and p.name != "tokenizer.json":
            tok_json = p.parent / "tokenizer.json"
            base_dir = p.parent
        elif p.is_file():
            tok_json = p
            base_dir = p.parent
        else:
            tok_json = p / "tokenizer.json"
            base_dir = p

        bos_id, eos_id, pad_id = -1, -1, -1
        cfg_file = base_dir / "config.json"
        if cfg_file.exists():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(cfg.get("bos_token_id"), int):
                    bos_id = cfg["bos_token_id"]
                if isinstance(cfg.get("eos_token_id"), int):
                    eos_id = cfg["eos_token_id"]
                elif isinstance(cfg.get("eos_token_id"), list) and cfg["eos_token_id"]:
                    eos_id = int(cfg["eos_token_id"][0])
                if isinstance(cfg.get("pad_token_id"), int):
                    pad_id = cfg["pad_token_id"]
                if isinstance(cfg.get("vocab_size"), int) and cfg["vocab_size"] > 0:
                    vocab_size_hint = int(cfg["vocab_size"])
            except Exception:
                pass

        if tok_json.exists():
            return cls._load_tokenizer_json(
                tok_json, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id, vocab_size_hint=vocab_size_hint
            )

        if p.is_file() and p.suffix.lower() == ".gguf":
            return cls.from_gguf(p, vocab_size_hint=vocab_size_hint)

        vocab_json = base_dir / "vocab.json"
        if vocab_json.exists():
            vocab_raw = json.loads(vocab_json.read_text(encoding="utf-8"))
            merges: List[Tuple[str, str]] = []
            merges_txt = base_dir / "merges.txt"
            if merges_txt.exists():
                for line in merges_txt.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) == 2:
                        merges.append((parts[0], parts[1]))
            return cls(
                vocab=vocab_raw,
                merges=merges,
                bos_token_id=bos_id,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                vocab_size=max(vocab_size_hint, len(vocab_raw)),
                byte_level=bool(merges),
                backend_name="vocab-json-bpe",
            )

        return cls(
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            vocab_size=vocab_size_hint,
            backend_name="fallback-byte",
        )

    @classmethod
    def from_gguf(cls, gguf_path: Path, vocab_size_hint: int = 32000) -> "NexusTokenizer":
        """Read tokenizer.ggml.{tokens, merges, token_type} directly from a GGUF v2/v3 file."""
        with open(gguf_path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Invalid GGUF file: {gguf_path}")
            version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            def _read_u32() -> int:
                return struct.unpack("<I", f.read(4))[0]

            def _read_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")

            def _read_scalar(vtype: int) -> Any:
                fmt_map = {
                    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
                }
                if vtype == 8:
                    return _read_str()
                fmt = fmt_map[vtype]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

            def _skip_val(vtype: int) -> None:
                if vtype == 9:
                    elem_t = _read_u32()
                    cnt = struct.unpack("<Q", f.read(8))[0]
                    for _ in range(cnt):
                        _skip_val(elem_t)
                else:
                    _read_scalar(vtype)

            tokens: List[str] = []
            merges: List[Tuple[str, str]] = []
            token_types: List[int] = []
            bos_id, eos_id, pad_id = -1, -1, -1
            want_keys = {
                "tokenizer.ggml.tokens",
                "tokenizer.ggml.merges",
                "tokenizer.ggml.token_type",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.padding_token_id",
            }
            for _ in range(n_kv):
                k = _read_str()
                vtype = _read_u32()
                if k in want_keys:
                    if vtype == 9:
                        elem_t = _read_u32()
                        cnt = struct.unpack("<Q", f.read(8))[0]
                        arr = [_read_scalar(elem_t) for _ in range(cnt)]
                        if k == "tokenizer.ggml.tokens":
                            tokens = [str(x) for x in arr]
                        elif k == "tokenizer.ggml.merges":
                            for m in arr:
                                parts = str(m).split(" ")
                                if len(parts) == 2:
                                    merges.append((parts[0], parts[1]))
                        elif k == "tokenizer.ggml.token_type":
                            token_types = [int(x) for x in arr]
                    else:
                        val = int(_read_scalar(vtype))
                        if k == "tokenizer.ggml.bos_token_id":
                            bos_id = val
                        elif k == "tokenizer.ggml.eos_token_id":
                            eos_id = val
                        elif k == "tokenizer.ggml.padding_token_id":
                            pad_id = val
                else:
                    _skip_val(vtype)

        vocab: Dict[str, int] = {}
        added_tokens: Dict[str, int] = {}
        for i, tok in enumerate(tokens):
            tt = token_types[i] if i < len(token_types) else 1
            vocab[tok] = i
            if tt in (3, 4) or (tok.startswith("<|") and tok.endswith("|>")):
                added_tokens[tok] = i
        return cls(
            vocab=vocab,
            merges=merges,
            added_tokens=added_tokens,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            vocab_size=max(vocab_size_hint, len(vocab)),
            byte_level=True,
            sp_space_prefix=False,
            backend_name="gguf-bpe",
        )

    @classmethod
    def _load_tokenizer_json(
        cls,
        tok_json: Path,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        vocab_size_hint: int,
    ) -> "NexusTokenizer":
        raw = json.loads(tok_json.read_text(encoding="utf-8"))
        model = raw.get("model", {})
        model_type = str(model.get("type", "")).lower()

        raw_vocab = model.get("vocab", {})
        vocab: Dict[str, int] = {}
        if isinstance(raw_vocab, dict):
            vocab = {str(k): int(v) for k, v in raw_vocab.items()}
        elif isinstance(raw_vocab, list):
            # Unigram format: [[piece, score], ...]
            for idx, item in enumerate(raw_vocab):
                if isinstance(item, list) and item:
                    vocab[str(item[0])] = idx

        added_tokens: Dict[str, int] = {}
        for item in raw.get("added_tokens", []):
            content = item.get("content")
            tid = item.get("id")
            if isinstance(content, str) and isinstance(tid, int):
                added_tokens[content] = tid
                low = content.lower()
                if bos_id < 0 and ("bos" in low or content == "<s>"):
                    bos_id = tid
                if eos_id < 0 and ("eos" in low or content in ("</s>", "<|endoftext|>", "<|eot_id|>")):
                    eos_id = tid
                if pad_id < 0 and "pad" in low:
                    pad_id = tid

        merges: List[Tuple[str, str]] = []
        for m in model.get("merges", []):
            if isinstance(m, str):
                parts = m.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(m, list) and len(m) == 2:
                merges.append((str(m[0]), str(m[1])))

        pre_tok = raw.get("pre_tokenizer") or {}
        pre_str = json.dumps(pre_tok)
        byte_level = "ByteLevel" in pre_str
        sp_prefix = "Metaspace" in pre_str or any(tok.startswith("▁") for tok in list(vocab.keys())[:256])

        # Try optional fast `tokenizers` library when installed, keeping pure-Python decode metadata
        hf_fast = None
        try:
            from tokenizers import Tokenizer as HFTokenizer  # type: ignore
            hf_fast = HFTokenizer.from_file(str(tok_json))
        except Exception:
            hf_fast = None

        return cls(
            vocab=vocab,
            merges=merges,
            added_tokens=added_tokens,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            vocab_size=max(vocab_size_hint, len(vocab) + len(added_tokens)),
            byte_level=byte_level,
            sp_space_prefix=sp_prefix,
            backend_name=f"hf-{model_type or 'bpe'}{'-fast' if hf_fast else '-purepy'}",
            hf_fast_tokenizer=hf_fast,
        )

    def _bpe(self, token: str) -> List[str]:
        if token in self.vocab and len(token) <= 1:
            return [token]
        word = list(token)
        if len(word) <= 1 or not self.merges_ranks:
            return word

        while len(word) > 1:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = 1 << 60
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.merges_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            a, b = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def _encode_piece(self, text: str) -> List[int]:
        if not text:
            return []
        if not self.vocab:
            return [(b + 1) % self.vocab_size for b in text.encode("utf-8")]

        if self.merges_ranks:
            ids: List[int] = []
            # Split into chunks preserving leading whitespace / words / punctuation
            chunks = re.findall(r"\s+\S+|\S+|\s+", text)
            for chunk in chunks:
                if self.byte_level:
                    encoded = "".join(self._b2u[b] for b in chunk.encode("utf-8"))
                elif self.sp_space_prefix:
                    encoded = chunk.replace(" ", "▁")
                else:
                    encoded = chunk
                if encoded in self.vocab:
                    ids.append(self.vocab[encoded])
                    continue
                for sub in self._bpe(encoded):
                    if sub in self.vocab:
                        ids.append(self.vocab[sub])
                    else:
                        # Byte/char longest-match fallback
                        for ch in sub:
                            ids.append(self.vocab.get(ch, self._unk_id))
            return ids

        # WordLevel / greedy longest-match fallback
        ids = []
        i = 0
        work = text.replace(" ", "▁") if self.sp_space_prefix else text
        tokens = re.findall(r"\S+|\s+", work)
        for tok in tokens:
            if tok in self.vocab:
                ids.append(self.vocab[tok])
            else:
                j = 0
                while j < len(tok):
                    matched = None
                    max_l = min(len(tok) - j, 32)
                    for l in range(max_l, 0, -1):
                        cand = tok[j : j + l]
                        if cand in self.vocab:
                            matched = self.vocab[cand]
                            j += l
                            break
                    if matched is None:
                        ids.append(self.vocab.get(tok[j], self._unk_id))
                        j += 1
                    else:
                        ids.append(matched)
        return ids

    def encode(self, text: str, add_bos: bool = False) -> List[int]:
        if not text:
            return [self.bos_token_id] if (add_bos and self.bos_token_id >= 0) else []
        if self._hf_fast is not None:
            try:
                ids = list(self._hf_fast.encode(text, add_special_tokens=False).ids)
                if add_bos and self.bos_token_id >= 0:
                    ids = [self.bos_token_id] + ids
                return [t % self.vocab_size for t in ids]
            except Exception:
                pass

        ids: List[int] = []
        if add_bos and self.bos_token_id >= 0:
            ids.append(self.bos_token_id)

        if self.added_tokens:
            escaped = sorted(self.added_tokens.keys(), key=len, reverse=True)
            pattern = re.compile("|".join(re.escape(k) for k in escaped))
            pos = 0
            for m in pattern.finditer(text):
                if m.start() > pos:
                    ids.extend(self._encode_piece(text[pos : m.start()]))
                ids.append(self.added_tokens[m.group(0)])
                pos = m.end()
            if pos < len(text):
                ids.extend(self._encode_piece(text[pos:]))
        else:
            ids.extend(self._encode_piece(text))

        return [int(t) % self.vocab_size for t in ids]

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        if not token_ids:
            return ""
        if self._hf_fast is not None:
            try:
                return str(self._hf_fast.decode(token_ids, skip_special_tokens=skip_special_tokens))
            except Exception:
                pass

        if not self.vocab:
            raw = bytes((int(t) - 1) & 0xFF for t in token_ids if int(t) > 0)
            return raw.decode("utf-8", errors="replace")

        special_ids = set()
        if skip_special_tokens:
            for tid in (self.bos_token_id, self.eos_token_id, self.pad_token_id):
                if tid >= 0:
                    special_ids.add(tid)

        pieces: List[str] = []
        for tid in token_ids:
            if int(tid) in special_ids:
                continue
            pieces.append(self.id_to_token.get(int(tid), ""))
        joined = "".join(pieces)

        if self.byte_level:
            buf = bytearray()
            out_chars: List[str] = []
            for ch in joined:
                if ch in self._u2b:
                    buf.append(self._u2b[ch])
                else:
                    if buf:
                        out_chars.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    out_chars.append(ch)
            if buf:
                out_chars.append(buf.decode("utf-8", errors="replace"))
            return "".join(out_chars)

        if self.sp_space_prefix:
            joined = joined.replace("▁", " ").lstrip()
        return joined


def load_tokenizer(path_or_model: Optional[str], vocab_size_hint: int = 32000) -> NexusTokenizer:
    return NexusTokenizer.from_path(path_or_model, vocab_size_hint=vocab_size_hint)

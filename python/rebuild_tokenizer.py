"""Rebuilds Gemma's tokenizer.model from the tokenizer.json saved in Colab.

    uv run --project python python python/rebuild_tokenizer.py data/gemma-emoji

llama.cpp needs the SentencePiece file for Gemma, but recent transformers versions
only save tokenizer.json. Both hold the same vocabulary, so nothing is downloaded.
"""
import json
import sys
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
from transformers import AutoTokenizer

folder = Path(sys.argv[1])
data = json.loads((folder / "tokenizer.json").read_text())
vocab = data["model"]["vocab"]
added = {t["id"]: t["special"] for t in data["added_tokens"]}

# SentencePiece merges the best-scoring piece first. Gemma's IDs follow merge order,
# so -ID works as the score. Added tokens (such as runs of newlines) are matched whole
# instead of merged, so their order does not matter. Stop if this ever stops being true.
merged = [vocab["".join(m if isinstance(m, list) else m.split(" "))] for m in data["model"]["merges"]]
merged = [token_id for token_id in merged if token_id not in added]
if merged != sorted(merged):
    raise SystemExit("Token IDs do not follow merge order; the scores would be wrong")

Piece = pb.ModelProto.SentencePiece
model = pb.ModelProto()
for token, token_id in sorted(vocab.items(), key=lambda item: item[1]):
    if token == data["model"]["unk_token"]:
        kind = Piece.UNKNOWN
    elif token_id in added:
        kind = Piece.CONTROL if added[token_id] else Piece.USER_DEFINED
    elif len(token) == 6 and token.startswith("<0x"):
        kind = Piece.BYTE
    else:
        kind = Piece.NORMAL
    model.pieces.add(piece=token, score=-float(token_id), type=kind)
model.trainer_spec.model_type = pb.TrainerSpec.BPE
model.trainer_spec.vocab_size = len(vocab)
model.trainer_spec.byte_fallback = True
model.trainer_spec.unk_id = vocab[data["model"]["unk_token"]]
model.trainer_spec.bos_id, model.trainer_spec.eos_id, model.trainer_spec.pad_id = (
    vocab["<bos>"], vocab["<eos>"], vocab["<pad>"])
model.normalizer_spec.add_dummy_prefix = False
model.normalizer_spec.remove_extra_whitespaces = False

# Both tokenizers must agree before the file is worth saving.
rebuilt = spm.SentencePieceProcessor(model_proto=model.SerializeToString())
original = AutoTokenizer.from_pretrained(folder)
texts = (Path(__file__).parent.parent / "scripts/emoji_prompts.txt").read_text().splitlines()
texts += ["Translate this text to emoji: \n\n", "🌊🏖️😎 👩‍💻", "naïve  café, 東京!", "x = 3.14;\n\tprint(x)", "ꙮ𓀀"]
for text in texts:
    if rebuilt.encode(text) != original.encode(text, add_special_tokens=False):
        raise SystemExit(f"Tokenizers disagree on {text!r}")
(folder / "tokenizer.model").write_bytes(model.SerializeToString())
print(f"Saved {folder / 'tokenizer.model'}: {len(vocab)} pieces, same tokens on {len(texts)} texts")

"""Capacity screen: the unchanged v10 supervised trainer with a larger pretrained BERT.

The data, schema heads, seed, batch size, epochs, schedule and evaluation are the
ones in train_encoder_catalogue.py. Changes, each applied as an exact, checked
source substitution:
  * backbone directory (a Google small-BERT with the identical uncased vocabulary),
  * encoder learning rate (passed explicitly; tiny keeps 3e-4),
  * supervised loss = washer_encoder_hard25.gold_loss (25% of option absence loss
    on the two hardest absent options), the one loss change that improved v10.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TINY_VOCAB_SHA = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def substitute(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of: {old!r}")
    return source.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, type=Path)
    parser.add_argument("--backbone-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--encoder-lr", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    backbone = args.backbone.resolve()
    if digest(backbone / "vocab.txt") != TINY_VOCAB_SHA:
        raise ValueError("Backbone vocabulary differs from the BERT-tiny vocabulary")
    files = {name: digest(backbone / name) for name in ("config.json", "vocab.txt", "pytorch_model.bin")}

    sys.path.insert(0, str(HERE))
    import washer_encoder
    import washer_encoder_data
    import washer_encoder_hard25
    from transformers import BertModel

    original_manifest = washer_encoder_data.manifest

    def manifest(max_length=128):
        data = original_manifest(max_length)  # still verifies the bundled tokenizer files
        data.update(backbone=args.backbone_id, revision=args.revision, backbone_files=files,
                    tokenizer="bert-tiny vocabulary (identical SHA-256)",
                    loss="washer_encoder_hard25.gold_loss hard_fraction=0.25",
                    encoder_lr=args.encoder_lr)
        return data

    @classmethod
    def pretrained(cls):
        return cls(BertModel.from_pretrained(backbone, local_files_only=True))

    washer_encoder.WasherEncoder.pretrained = pretrained

    source = (HERE / "train_encoder_catalogue.py").read_text(encoding="utf-8")
    source = substitute(source, "from washer_encoder import WasherEncoder, gold_loss, predictions",
                        "from washer_encoder import WasherEncoder, predictions\n"
                        "from washer_encoder_hard25 import gold_loss")
    source = substitute(source, "from washer_encoder_data import BACKBONE, collate, manifest, prepared_rows, tokenizer",
                        "from washer_encoder_data import collate, prepared_rows, tokenizer")
    source = substitute(source, "dict(params=model.encoder.parameters(), lr=3e-4)",
                        "dict(params=model.encoder.parameters(), lr=ENCODER_LR)")
    source = substitute(source, 'if __name__ == "__main__":', 'if False:')
    namespace = dict(__name__="capacity_trainer", __file__=str(HERE / "train_encoder_catalogue.py"),
                     BACKBONE=backbone, manifest=manifest, ENCODER_LR=args.encoder_lr)
    exec(compile(source, "train_encoder_catalogue.py[capacity]", "exec"), namespace)
    namespace["train"](args.output)
    report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
    print(json.dumps(dict(event="capacity_arm_complete", backbone=args.backbone_id,
                          parameters=report["parameters"], selected_epoch=report.get("selected_epoch"),
                          validation=[dict(epoch=v["epoch"], **{k: v[k] for k in v if k in ("exact", "exact_match", "correct")})
                                      for v in report["validation"]])), flush=True)


if __name__ == "__main__":
    main()

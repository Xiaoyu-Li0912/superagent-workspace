"""Prepare pinned offline encoders; optional tools are downloaded only on request."""
import argparse
import os
from pathlib import Path

MODELS = {
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "mixedbread-ai/mxbai-embed-large-v1": "b33106f585b9ce46904ad7443a3b52b7a63e231c",
    "intfloat/e5-large-v2": "f169b11e22de13617baa190a028a32f3493550b6",
    "google/siglip-base-patch16-224": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    "facebook/dinov2-large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("pretrained/huggingface"))
    parser.add_argument("--optional", action="store_true", help="Also prepare all three optional experiment tools")
    parser.add_argument("--download", action="store_true", help="Allow downloads; otherwise check only")
    args = parser.parse_args()
    os.environ["HF_HOME"] = str(args.cache.resolve())
    if args.download:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    selected = list(MODELS) if args.optional else list(MODELS)[:2]
    for model in selected:
        revision = MODELS[model]
        snapshot = Path(snapshot_download(
            repo_id=model, revision=revision, cache_dir=str(args.cache.resolve() / "hub"),
            local_files_only=not args.download,
        ))
        if not any(snapshot.glob("*.safetensors")) and not (snapshot / "pytorch_model.bin").exists():
            raise FileNotFoundError(f"Missing model weights: {snapshot}")
        AutoConfig.from_pretrained(snapshot, local_files_only=True)
        if model not in {"facebook/dinov2-large"}:
            AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        reference = snapshot.parent.parent / "refs/main"
        if args.download:
            reference.parent.mkdir(parents=True, exist_ok=True)
            reference.write_text(revision, encoding="utf-8")
        elif not reference.exists() or reference.read_text().strip() != revision:
            raise ValueError(f"Offline main reference does not match pinned revision: {model}")
        print(f"OK {model} @ {revision}")
    print("Offline cache ready. Set both HF_HOME and DSH_HF_CACHE to:", args.cache.resolve())


if __name__ == "__main__":
    main()

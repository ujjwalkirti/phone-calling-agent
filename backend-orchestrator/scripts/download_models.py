"""One-time script to download the Piper ONNX voice model into models/."""

from pathlib import Path
import urllib.request

BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
FILES = ("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json")


def main() -> None:
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    for name in FILES:
        dest = models_dir / name
        if dest.exists():
            print(f"Already exists: {dest}")
            continue
        url = f"{BASE}/{name}"
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    print("Done.")


if __name__ == "__main__":
    main()

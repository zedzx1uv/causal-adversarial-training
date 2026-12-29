"""Offline checks that require no machine-learning dependencies."""
import ast
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    scripts = sorted(root.rglob("*.py"))
    for path in scripts:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    prohibited = {".pem", ".key", ".docx", ".pdf", ".pt", ".pth", ".bin", ".safetensors"}
    bad = [str(p.relative_to(root)) for p in root.rglob("*")
           if p.is_file() and (p.suffix in prohibited or p.name.startswith(".env"))]
    if bad:
        raise SystemExit("Unexpected release files: " + ", ".join(bad))
    print(f"PASS: {len(scripts)} Python files parse; no prohibited release artifacts found.")


if __name__ == "__main__":
    main()

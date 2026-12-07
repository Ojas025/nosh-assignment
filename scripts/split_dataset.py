"""Make leakage-safe dev/eval split by source stem, never by augmented filename."""

from pathlib import Path
import shutil
import hashlib
import json
from common import cli, setup, images


def group_key(p):
    # Roboflow names have source id before `.rf.<hash>`; all same source stay together.
    return p.name.split(".rf.")[0].lower()


def main():
    p = cli("Create deterministic 4:1 dev/eval image split")
    p.add_argument("--input", type=Path, default=Path("dataset"))
    p.add_argument("--output", type=Path, default=Path("artifacts/split"))
    a = p.parse_args()
    setup(a, "split")
    src = images(a.input)
    groups = {}
    for x in src:
        groups.setdefault(group_key(x), []).append(x)
    keys = sorted(
        groups, key=lambda k: hashlib.sha1(f"{a.seed}:{k}".encode()).hexdigest()
    )
    n_eval = max(1, round(len(keys) / 5))
    eval_keys = set(keys[:n_eval])
    if a.output.exists():
        shutil.rmtree(a.output)
    manifest = []
    for k, ps in groups.items():
        split = "eval" if k in eval_keys else "dev"
        for pth in ps:
            out = a.output / split / pth.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pth, out)
            manifest.append(
                {"source": str(pth), "path": str(out), "group": k, "split": split}
            )
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"groups={len(groups)} dev={sum(x['split'] == 'dev' for x in manifest)} eval={sum(x['split'] == 'eval' for x in manifest)}"
    )


if __name__ == "__main__":
    main()

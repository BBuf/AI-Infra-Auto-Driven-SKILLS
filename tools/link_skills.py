"""Preview or create local skill symlinks without replacing user files."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def discover(root: Path) -> dict[str, Path]:
    result = {}
    entries = sorted((root / "skills").rglob("SKILL.md"))
    entries.append(root / "model-pr-optimization-history" / "SKILL.md")
    for entry in entries:
        # The checkout uses plain, unquoted frontmatter names. Fail closed if
        # that convention changes instead of guessing from the directory name.
        parts = entry.read_text(encoding="utf-8").split("---\n", 2)
        if len(parts) != 3 or parts[0]:
            raise ValueError(f"Missing frontmatter in {entry}")
        names = re.findall(r"^name:[ \t]*([a-z0-9]+(?:-[a-z0-9]+)*)[ \t]*$", parts[1], re.M)
        if len(names) != 1 or names[0] in result:
            raise ValueError(f"Missing, invalid or duplicate skill name in {entry}")
        result[names[0]] = entry.parent.resolve()
    return result


def install(skills: dict[str, Path], destination: Path, *, apply: bool) -> None:
    destination = destination.expanduser().resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Expected a skill directory at {destination}")
    pending = {}
    conflicts = []
    for name, source in skills.items():
        target = destination / name
        if target.is_symlink() and target.resolve() == source:
            print(f"unchanged  {target}")
        elif target.exists() or target.is_symlink():
            conflicts.append(str(target))
        else:
            pending[target] = source
    if conflicts:
        raise ValueError("No changes made. Existing entries differ:\n" + "\n".join(conflicts))
    for target, source in pending.items():
        print(f"link  {target} -> {source}")
    if apply and pending:
        destination.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            for target, source in pending.items():
                target.symlink_to(source, target_is_directory=True)
                created.append(target)
        except OSError:
            for target in reversed(created):
                if target.is_symlink() and target.readlink() == pending[target]:
                    target.unlink()
            raise
    print(f"{len(skills)} skills checked, {len(pending)} {'created' if apply else 'planned'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True, help="Client skill directory")
    parser.add_argument("--apply", action="store_true", help="Create missing links after checking all entries")
    args = parser.parse_args()
    try:
        install(discover(Path(__file__).resolve().parents[1]), args.dest, apply=args.apply)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()

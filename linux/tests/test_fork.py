"""What this fork owes to those it builds on: every file it changed says so, LINUX-PORT.md lists them all, and models are read again.

Compared with embwl0x's commit that LINUX-PORT.md names. A copy without the history, such as a package, can only compare the
marks with the table.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MARK = re.compile(r"\b(Modified|Added) \d{4}-\d\d-\d\d by qxp1X, unofficial Linux work\b")
FOLDERS = ("linux", "mac", "gpu", "tools", "examples", "Ashen Core")


def git(*args, root=ROOT):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)


def marked(path):
    """Whether a file says near its top that this fork changed or added it."""
    try: found = MARK.search("\n".join(path.read_text().splitlines()[:70]))
    except UnicodeDecodeError: return None
    return found and found[1]


def base(root=ROOT):
    return re.search(r"at commit `([0-9a-f]{7,40})`", (root/"LINUX-PORT.md").read_text())[1]


def changes(root=ROOT):
    """Every file of the repository that differs from the base, with A for a new one. What git does not know, such as somebody's own
    scene, does not count before `git add`. None without the history."""
    told = git("-c", "core.quotePath=false", "diff", "--no-renames", "--name-status", base(root), root=root)
    if told.returncode: return None
    return {name: kind for kind, name in (row.split("\t") for row in told.stdout.splitlines()) if kind != "D"}


def table(root=ROOT):
    text = (root/"LINUX-PORT.md").read_text().partition("\n## Files changed\n")[2].partition("\n## ")[0]
    return {name: "A" if new else "M" for name, new in re.findall(r"^\| `([^`]+)` \| (New\. )?\S.* \|$", text, re.M)}


def faults(root=ROOT):
    """What is wrong with the marks and the table."""
    listed, known = table(root), changes(root)
    history = known is not None
    if not history:                              # a package also has a README of its own and leaves some files out
        known = {str(p.relative_to(root)): {"Added": "A", "Modified": "M"}[mark] for folder in ("", *FOLDERS) for p in
                 ((root/folder).rglob("*") if folder else root.glob("*")) if p.is_file() and p.suffix in (".py", ".md", ".sh", ".glsl") and (mark := marked(p))}
    for name, kind in sorted(known.items()):
        if (mark := marked(root/name)) != {"A": "Added", "M": "Modified"}.get(kind): yield f"{name}: the mark near its top should be {'Added' if kind == 'A' else 'Modified'}, not {mark}"
        if listed.get(name) != kind: yield f"{name}: not in the table of LINUX-PORT.md" if name not in listed else f"{name}: new or not, the table is wrong"
    if history: yield from (f"{name}: in the table, and not changed" for name in sorted({*listed}-{*known}))


def readers(source):
    """The four numbers of models.reader(): glTF on Linux, glTF on a Mac, FBX, other files."""
    return tuple(map(int, re.search(r"return (\d+) if LOCAL_IMPORT else (\d+)\n +return (\d+) if .* else (\d+)$", source, re.M).groups()))


class Fork(unittest.TestCase):
    def test_every_changed_file_says_so_and_is_listed(self):
        self.assertEqual([*faults()], [], "\nSee the last step of taking over a new version in LINUX-PORT.md")

    def test_the_check_finds_what_is_missing(self):
        """In a small repository of its own."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            commit = lambda: (git("add", "-A", root=root), git("-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "-qm", "x", root=root))
            git("init", "-q", root=root)
            (root/"linux").mkdir()
            for name in ("one", "two"): (root/f"linux/{name}.py").write_text('"""Text."""\n')
            commit()
            start = git("rev-parse", "HEAD", root=root).stdout.strip()
            note = "{} 2026-12-28 by qxp1X, unofficial Linux work"
            page = f"{note.format('Added')}\n\nat commit `{start}`\n\n## Files changed\n\n| File | Change |\n| --- | --- |\n| `LINUX-PORT.md` | New. This page |\n"
            (root/"LINUX-PORT.md").write_text(page)
            self.assertEqual([*faults(root)], ["LINUX-PORT.md: in the table, and not changed"])       # git does not know it yet
            git("add", "LINUX-PORT.md", root=root)
            for name in ("my scene.py", "příběh.md"): (root/"linux"/name).write_text("x = 1\n")        # somebody's own
            (root/"linux/own.bin").write_bytes(b"\xff\x00")
            self.assertEqual([*faults(root)], [])
            for name in ("my scene.py", "příběh.md", "own.bin"): (root/"linux"/name).unlink()
            (root/"linux/one.py").write_text('"""Text."""\nx = 1\n')
            (root/"linux/new.py").write_text("x = 1\n")
            commit()
            said = "\n".join(faults(root))
            for name in ("one", "new"):
                self.assertIn(f"linux/{name}.py: the mark", said)
                self.assertIn(f"linux/{name}.py: not in the table", said)
            (root/"linux/one.py").write_text(f'"""Text.\n\n{note.format("Modified")}: x."""\nx = 1\n')
            (root/"linux/new.py").write_text(f'"""{note.format("Added")}."""\n')
            (root/"LINUX-PORT.md").write_text(page+"| `linux/one.py` | X |\n| `linux/new.py` | New. It |\n| `linux/two.py` | Nothing |\n")
            self.assertEqual([*faults(root)], ["linux/two.py: in the table, and not changed"])
            # A package has no history, and there a mark without a row still shows.
            (root/"LINUX-PORT.md").write_text(page.replace(start, "0"*40)+"| `linux/one.py` | X |\n")
            self.assertEqual([*faults(root)], ["linux/new.py: not in the table of LINUX-PORT.md"])

    def test_import_numbers_are_above_those_of_embwl0x(self):
        """A number that was used for another reading would keep that reading of a file, and nothing would say so."""
        ours = readers((ROOT/"mac/studio/models.py").read_text())
        for number, before in zip(ours, (17, 18, 2, 2)): self.assertGreaterEqual(number, before)      # those this fork had already
        theirs = git("show", f"{base()}:mac/studio/models.py")
        if theirs.returncode: self.skipTest("this copy has no history to compare with")
        for number, other in zip(ours, readers(theirs.stdout)): self.assertGreater(number, other)


if __name__ == "__main__":
    unittest.main()

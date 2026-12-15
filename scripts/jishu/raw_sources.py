"""Read raw Jishu samples or local jobs without modifying their sources."""
from contextlib import contextmanager
import json
from pathlib import Path, PureWindowsPath
import re
import stat
import tempfile
import unicodedata
import zipfile


# One budget covers all siblings and all nested ZIPs, including intermediate bytes.
MAX_TOTAL_BYTES = 8 * 1024 ** 3
MAX_FILE_BYTES = 2 * 1024 ** 3
MAX_ENTRIES = 100_000
MAX_ZIP_DEPTH = 8


def _key(name):
    if (name in ("", ".", "..") or name.endswith((" ", ".")) or PureWindowsPath(name).is_reserved()
            or re.search(r'[\\/:\x00-\x1f<>"|?*]', name)):
        raise ValueError(f"Unsafe raw input name: {name!r}")
    return unicodedata.normalize("NFC", name).casefold()


def _kind(path):
    info = path.lstat()
    directory = stat.S_ISDIR(info.st_mode)
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1)):
        raise ValueError(f"Links or special files are not permitted: {path}")
    return directory


def _tree(root):
    """Iterative, stable traversal, including validation of ignored subtrees."""
    pending = [root]
    while pending:
        parent = pending.pop()
        dirs, files, names = [], [], set()
        for child in sorted(parent.iterdir(), key=lambda p: p.name.casefold()):
            key = _key(child.name)
            if key in names:
                raise ValueError(f"Raw paths collide ignoring case: {child}")
            names.add(key)
            (dirs if _kind(child) else files).append(child)
        pending.extend(reversed(dirs))
        yield parent, dirs, files


def _skip_signals(root):
    configs = list(root.rglob("afc_raw.json"))
    if len(configs) > 1:
        raise ValueError("Expected at most one afc_raw.json")
    if not configs:
        return False
    config = json.loads(configs[0].read_text(encoding="utf-8-sig"))
    mode = config.get("mode", "prepare")
    return mode == "predict" or (mode == "prepare" and config.get("observe") is False)


class _Stage:
    def __init__(self, root):
        self.root = root
        self.remaining = MAX_TOTAL_BYTES
        self.entries = 0
        self.paths = {}
        self.signals = {}

    def _reserve(self, parts, directory):
        # Also validate implicit parents (A/x and a/y collide on Windows).
        keys = []
        for i, name in enumerate(parts, 1):
            keys.append(_key(name))
            key = tuple(keys)
            explicit = i == len(parts)
            folder = directory or not explicit
            previous = self.paths.get(key)
            if previous:
                if previous[:2] != (name, folder) or (previous[2] and explicit):
                    raise ValueError(f"Raw ZIP paths collide: {'/'.join(parts)}")
                if not explicit:
                    continue
            self.paths[key] = (name, folder, explicit)
        return self.root.joinpath(*parts)

    def add(self, parts, is_dir, size, source, *, archive=None, item=None, depth=0):
        self.entries += 1
        if self.entries > MAX_ENTRIES or size < 0 or size > min(MAX_FILE_BYTES, self.remaining):
            raise ValueError(f"Raw ZIP expansion limit exceeded: {'/'.join(parts)}")
        self.remaining -= size
        target = self._reserve(parts, is_dir)
        if is_dir:
            target.mkdir(parents=True, exist_ok=True)
            return
        ext = target.suffix.casefold()
        if ext in (".csv", ".spl"):
            # The job's mode may itself be in a nested ZIP. Defer reading
            # signal bodies until all metadata is available.
            self.signals.setdefault(source, []).append((target, item, size))
            return
        if ext == ".zip":
            if depth >= MAX_ZIP_DEPTH:
                raise ValueError(f"Raw ZIP nesting limit exceeded: {target.name}")
            prefix = (*parts[:-1], target.stem)
            self._reserve(prefix, True).mkdir(parents=True, exist_ok=True)
            packed = source
            if item is not None:
                packed = self.root.parent / f"nested-{self.entries}.zip"
                self._copy(archive.open(item), packed, size)
            self.unpack(packed, prefix, depth + 1)
        else:
            self._copy(archive.open(item) if item is not None else source.open("rb"), target, size)

    def read_signals(self):
        for source, pending in self.signals.items():
            if pending[0][1] is None:
                (target, _, size), = pending
                self._copy(source.open("rb"), target, size)
            else:
                with zipfile.ZipFile(source) as archive:
                    for target, item, size in pending:
                        self._copy(archive.open(item), target, size)

    @staticmethod
    def _copy(stream, target, size):
        with stream:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                while block := stream.read(1024 * 1024):
                    size -= len(block)
                    if size < 0:
                        raise ValueError("Raw input exceeds its declared size")
                    output.write(block)
                if size:
                    raise ValueError("Raw input is shorter than its declared size")

    def unpack(self, source, prefix, depth):
        try:
            with zipfile.ZipFile(source) as archive:
                for item in archive.infolist():
                    name = item.orig_filename
                    directory = item.is_dir()
                    mode = stat.S_IFMT(item.external_attr >> 16)
                    if (item.flag_bits & 1 or item.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT
                            or mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG)
                            or (directory and item.file_size)):
                        raise ValueError(f"Unsafe ZIP member: {name!r}")
                    segments = name.removesuffix("/").split("/")
                    self.add((*prefix, *segments), directory, item.file_size, source,
                             archive=archive, item=item, depth=depth)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid ZIP at {'/'.join(prefix)}: {exc}") from exc


@contextmanager
def raw_root(input_dir, *, prediction=False):
    """Use unarchived trees in place. ZIPs get separate, short-lived directories."""
    source = Path(input_dir).absolute()
    for parent in reversed(source.parents):
        _kind(parent)
    folder = _kind(source)
    if folder:
        entries = list(_tree(source))
        if not any(p.suffix.casefold() == ".zip" for _, _, files in entries for p in files):
            yield source
            return
    elif source.suffix.casefold() != ".zip":
        raise ValueError(f"Expected a raw directory or ZIP: {source}")
    with tempfile.TemporaryDirectory(prefix="afc-raw-") as scratch:
        root = Path(scratch) / "data"
        root.mkdir()
        stage = _Stage(root)
        if folder:
            for _, dirs, files in entries:
                for child in dirs:
                    stage.add(child.relative_to(source).parts, True, 0, child)
                for child in files:
                    stage.add(child.relative_to(source).parts, False, child.stat().st_size, child)
        else:
            stage._reserve((source.stem,), True).mkdir()
            stage.unpack(source, (source.stem,), 1)
        if not prediction and not _skip_signals(root):
            stage.read_signals()
        yield root


def _scope(path):
    # The marker fields are ASCII in UTF-8/GB18030 and UTF-16 Scope exports.
    with path.open("rb") as stream:
        header = stream.read(65536).replace(b"\x00", b"")
    return b"SmplInfo" in header and b"ChannelInfo" in header


def discover(root, *, prediction=False):
    """One directory per sample. Digital input/output and local record subtrees belong to it."""
    root = Path(root)
    if not _kind(root):
        raise ValueError(f"Expected a raw directory: {root}")
    entries = list(_tree(root))
    prediction = prediction or _skip_signals(root)
    found, contained = [], set()
    for parent, dirs, files in entries:
        if parent in contained:
            contained.update(dirs)
            continue
        suffixes = {p.suffix.casefold() for p in files}
        if any(p.name.casefold() == "description.xml" for p in files):
            found.append(parent)
            contained.update(dirs)
            continue
        nc = [p.name for p in files if p.suffix.casefold() == ".nc"]
        if len(nc) > 1:
            raise ValueError(f"Multiple NC files in {parent}, provide separate sample directories: {nc}")
        if nc:
            if missing := {".txt", ".json"} - suffixes:
                raise ValueError(f"Missing {' and '.join(sorted(missing))} for NC file: {parent / nc[0]}")
            found.append(parent)
            contained.update(dirs)
        elif not prediction and any(_scope(p) for p in files if p.suffix.casefold() == ".csv"):
            found.append(parent)
    return found

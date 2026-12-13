"""The one source for setup checks and the model table.

The command-line installer and the Setup page both import this module.  It uses
only the Python standard library, so the installer can run before the web
packages exist.  It reads files and pure inputs; it never installs anything and
never starts a server.

The same rows are used in both places:

* a local GGUF is measured from its file;
* the planned quant is shown only when no file exists for it;
* the public full model is measured from the Hub file table when the caller
  supplies that table;
* the memory number is the file plus the measured KV anchor, labelled estimate.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

DEFAULT_CONTEXT = 262_144
CONTEXT_CHOICES = (4096, 8192, 16384, 32768, 65536, 131_072, 262_144)
QUANT_ORDER = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M")
PLANNED_QUANTS = ("Q3_K_M",)
DEFAULT_QUANT = "Q4_K_M"
KV_MEASURED_MIB = 1636
KV_MEASURED_CONTEXT = 262_144
MIN_FREE = 20_000_000_000
HUB_MODEL = "MrBubbaJ/Bubba1.7b"
HUB_GGUF_NOTE = "No GGUF file is uploaded in this repository yet."
CHECK_ORDER = (
    "os",
    "python",
    "venv",
    "packages",
    "torch",
    "card",
    "base",
    "model",
    "fit",
    "disk_project",
    "disk_model",
    "folder_space",
    "store",
    "port",
)


def human_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    number = float(max(0, value))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if number < 1000 or unit == "TB":
            return f"{number:.1f} {unit}" if unit != "B" else f"{int(number)} B"
        number /= 1000
    return f"{number:.1f} TB"


def human_mib(value: int | None) -> str:
    return f"{int(value or 0):,} MiB"


def clean_path(raw: str | Path, project: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else project / path


def free_bytes(path: Path) -> int:
    probe = path
    for _ in range(8):
        try:
            return int(shutil.disk_usage(probe).free)
        except OSError:
            if probe.parent == probe:
                break
            probe = probe.parent
    return 0


def hub_payload(repo: str, timeout: int = 15) -> dict[str, Any]:
    """Read the public Hub file table, with a plain failure for the caller."""

    url = "https://huggingface.co/api/models/" + urllib.parse.quote(repo, safe="/") + "?blobs=true"
    request = urllib.request.Request(url, headers={"User-Agent": "BubbaAI-setup/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except (OSError, ValueError, urllib.error.URLError) as exc:
        raise RuntimeError(f"the Hub did not answer for {repo}: {exc}") from None
    return payload if isinstance(payload, dict) else {}


def hub_size(payload: dict[str, Any]) -> tuple[int | None, bool, bool]:
    """The full-model bytes, separate from uploaded GGUF files.

    A repository can hold both the full safetensors model and serving GGUFs.
    Putting every file in one row overstated the full model by the size of all
    the GGUFs.  The full row is the non-GGUF files; the GGUFs get their own rows.
    """

    siblings = [item for item in (payload.get("siblings") or []) if isinstance(item, dict)]
    full = [
        item for item in siblings
        if not str(item.get("rfilename", "")).lower().endswith(".gguf")
    ]
    sizes = [item.get("size") for item in full if isinstance(item.get("size"), int)]
    total = sum(sizes) if sizes else None
    gguf = any(str(item.get("rfilename", "")).lower().endswith(".gguf") for item in siblings)
    return total, bool(full), gguf


def hub_ggufs(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in payload.get("siblings") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("rfilename") or "")
        size = item.get("size")
        if name.lower().endswith(".gguf") and isinstance(size, int):
            rows.append({"name": name, "size": size, "label": quant_label(Path(name))})
    return sorted(rows, key=lambda row: (QUANT_ORDER.index(row["label"]) if row["label"] in QUANT_ORDER else len(QUANT_ORDER), row["name"]))


def quant_label(path: Path) -> str:
    return path.stem.rsplit("-", 1)[-1].upper()


def local_ggufs(project: Path, paths: dict[str, Any], *, serving: bool = True) -> list[Path]:
    """Every GGUF in the configured roots and the serving config.

    No name filter and no one-file-per-quant rule: the table must show each
    file the machine actually has.  A resolved path appears once.
    """

    roots: list[Path] = []
    for value in (
        paths.get("gguf_root"),
        paths.get("base_model"),
        (paths.get("model_roots") or [""])[0] if isinstance(paths.get("model_roots"), list) else "",
    ):
        if value:
            roots.append(clean_path(str(value), project))
    if serving:
        try:
            payload = json.loads((project / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8"))
            gguf = payload.get("gguf") if isinstance(payload, dict) else None
            if gguf:
                roots.append(clean_path(str(gguf), project).parent)
        except (OSError, ValueError):
            pass
    found: dict[str, Path] = {}
    for root in roots:
        try:
            for path in sorted(root.glob("*.gguf")):
                if path.is_file() and not path.name.lower().startswith("ggml-vocab"):
                    found.setdefault(str(path.resolve()).lower(), path)
        except OSError:
            continue

    def order(path: Path) -> tuple[int, str]:
        label = quant_label(path)
        return (QUANT_ORDER.index(label) if label in QUANT_ORDER else len(QUANT_ORDER), path.name.lower())

    return sorted(found.values(), key=order)


def store_problem(store: Path) -> str | None:
    """The exact read-only store check used by the site and the installer."""

    if not store.is_file():
        return "The memory store is missing."
    try:
        connection = sqlite3.connect(
            f"file:{store.resolve().as_posix()}?mode=ro",
            uri=True,
            timeout=5.0,
        )
        try:
            connection.execute("PRAGMA query_only=ON")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            check = str(connection.execute("PRAGMA quick_check").fetchone()[0])
        finally:
            connection.close()
    except (OSError, sqlite3.Error) as exc:
        return f"The memory store cannot be read: {exc}."
    if check.lower() != "ok":
        return f"The memory store did not pass its read check: {check}."
    if version < 4:
        return f"The memory store is an older schema ({version}); this build needs version 4."
    return None


def setup_choice(project: Path) -> tuple[str, int]:
    """The saved quant and context, from the same settings file the site uses."""

    try:
        payload = json.loads((project / "TrainWebsite" / "data" / "site" / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DEFAULT_QUANT, DEFAULT_CONTEXT
    setup = payload.get("setup") if isinstance(payload, dict) else None
    if not isinstance(setup, dict) or not setup.get("chosen"):
        return DEFAULT_QUANT, DEFAULT_CONTEXT
    quant = str(setup.get("quant") or DEFAULT_QUANT)
    try:
        context = int(setup.get("context") or DEFAULT_CONTEXT)
    except (TypeError, ValueError):
        context = DEFAULT_CONTEXT
    return (quant, context if context in CONTEXT_CHOICES else DEFAULT_CONTEXT)


def model_files(base: Path | None) -> tuple[bool, str]:
    """The exact model-file rule used by both surfaces."""

    if base is None:
        return False, "No base folder is named in configs/paths.json."
    if not base.is_dir():
        return False, f"The base folder is missing: {base}."
    missing: list[str] = []
    if not (base / "config.json").is_file():
        missing.append("config.json")
    if not any(
        (base / name).is_file()
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json", "spiece.model")
    ):
        missing.append("a tokenizer file")
    if not any(base.glob("*.safetensors")) and not any(base.glob("*.bin")) and not any(base.glob("*.gguf")):
        missing.append("a weight file (.safetensors, .bin or .gguf)")
    if missing:
        return False, f"{base} is missing {', '.join(missing)}."
    return True, f"{base} has config.json, a tokenizer and weights."


def folder_space(
    project: Path,
    paths: dict[str, Any],
    *,
    free: Callable[[Path], int] = free_bytes,
) -> tuple[bool, str]:
    parts: list[str] = []
    ok = True
    specs = [
        ("models", (paths.get("model_roots") or [""])[0] if isinstance(paths.get("model_roots"), list) else paths.get("model_roots")),
        ("datasets", paths.get("datasets_root")),
        ("snapshots", paths.get("snapshots_root")),
        ("GGUFs", paths.get("gguf_root")),
    ]
    for label, value in specs:
        if not value:
            continue
        folder = clean_path(str(value), project)
        available = int(free(folder))
        parts.append(f"{label} {folder} has {human_bytes(available)} free")
        ok = ok and available >= MIN_FREE
    return ok, "; ".join(parts) + "." if parts else "No big folders are configured yet."


def kv_bytes(context: int) -> int:
    return int(round(KV_MEASURED_MIB * 1_048_576 * int(context) / KV_MEASURED_CONTEXT))


def model_rows(
    project: Path,
    paths: dict[str, Any],
    *,
    context: int = DEFAULT_CONTEXT,
    card_free_mib: int = 0,
    hub_size: int | None = None,
    hub_ok: bool = False,
    hub_gguf: bool = False,
    hub_gguf_rows: list[dict[str, Any]] | None = None,
    hub_error: str = "",
    include_hub: bool = True,
) -> list[dict[str, Any]]:
    """The one model table: every local GGUF and the public full model."""

    free = int(card_free_mib or 0) * 1_048_576
    rows: list[dict[str, Any]] = []
    for path in local_ggufs(project, paths):
        try:
            size = int(path.stat().st_size)
        except OSError:
            continue
        need = size + kv_bytes(context)
        rows.append(
            {
                "label": quant_label(path),
                "name": path.name,
                "path": str(path),
                "kind": "GGUF",
                "built": True,
                "bytes": size,
                "size": size,
                "size_source": "measured file",
                "need": need,
                "needs_bytes": need,
                "memory_source": "estimate: file + KV",
                "fit": "fits" if free and need <= free else ("does not fit" if free else "not checked"),
                "verdict": "fits" if free and need <= free else ("fits_smaller" if free and _fits_smaller(path, context, free) else ("no_fit" if free else "unknown")),
                "detail": f"{quant_label(path)} at {context:,} tokens. The file is measured; the KV part is an estimate.",
            }
        )
    built = {row["label"] for row in rows}
    for label in PLANNED_QUANTS:
        if label in built:
            continue
        rows.append(
            {
                "label": label,
                "name": label,
                "path": None,
                "kind": "GGUF",
                "built": False,
                "bytes": None,
                "size": None,
                "size_source": "not built",
                "need": None,
                "needs_bytes": None,
                "memory_source": "not built",
                "fit": "not built",
                "verdict": "not_built",
                "detail": "Not built yet. There is no file to measure.",
            }
        )
    if include_hub:
        if hub_ok and hub_size:
            need = int(hub_size) + kv_bytes(context)
            fit = "fits" if free and need <= free else ("does not fit" if free else "not checked")
            uploaded = len(hub_gguf_rows or [])
            rows.insert(
                0,
                {
                    "label": HUB_MODEL,
                    "name": HUB_MODEL,
                    "path": None,
                    "kind": "full model (safetensors)",
                    "built": True,
                    "bytes": int(hub_size),
                    "size": int(hub_size),
                    "size_source": "measured Hub",
                    "need": need,
                    "needs_bytes": need,
                    "memory_source": "estimate: Hub files + KV",
                    "fit": fit,
                    "verdict": "fits" if fit == "fits" else "no_fit" if fit == "does not fit" else "unknown",
                    "detail": (f"{uploaded} GGUF file(s) are uploaded; they have their own rows." if uploaded else HUB_GGUF_NOTE) + " This row is the full model, not a serving GGUF.",
                },
            )
            for item in hub_gguf_rows or []:
                size = int(item["size"])
                need = size + kv_bytes(context)
                fit = "fits" if free and need <= free else ("does not fit" if free else "not checked")
                rows.insert(
                    1,  # after the full row, before local files
                    {
                        "label": item.get("label") or quant_label(Path(str(item["name"]))),
                        "name": str(item["name"]),
                        "path": None,
                        "kind": "Hub GGUF",
                        "built": True,
                        "bytes": size,
                        "size": size,
                        "size_source": "measured Hub",
                        "need": need,
                        "needs_bytes": need,
                        "memory_source": "estimate: Hub file + KV",
                        "fit": fit,
                        "verdict": "fits" if fit == "fits" else "no_fit" if fit == "does not fit" else "unknown",
                        "detail": "Uploaded GGUF. The file size is measured from the Hub; the KV part is an estimate.",
                    },
                )
        else:
            rows.insert(
                0,
                {
                    "label": HUB_MODEL,
                    "name": HUB_MODEL,
                    "path": None,
                    "kind": "full model",
                    "built": False,
                    "bytes": None,
                    "size": None,
                    "size_source": "not uploaded or not reachable",
                    "need": None,
                    "needs_bytes": None,
                    "memory_source": "not measured",
                    "fit": "not checked",
                    "verdict": "unknown",
                    "detail": hub_error or "The Hub did not report this repository.",
                },
            )
    return rows


def _fits_smaller(path: Path, context: int, free: int) -> bool:
    try:
        size = int(path.stat().st_size)
    except OSError:
        return False
    return any(choice < context and size + kv_bytes(choice) <= free for choice in CONTEXT_CHOICES)


def fit_rows(rows: Iterable[dict[str, Any]], context: int, free_mib: int) -> list[dict[str, Any]]:
    """Every row at one context, keeping the shared measured and estimate labels."""

    free = int(free_mib or 0) * 1_048_576
    result: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        label = str(row.get("label") or row.get("name") or "")
        if label == HUB_MODEL:
            continue
        if not row.get("built") or row.get("bytes") is None:
            row.update(
                needs_bytes=None,
                verdict="not_built",
                fits_context=None,
                detail="Not built yet. There is no file to measure.",
            )
            result.append(row)
            continue
        size = int(row["bytes"])
        need = size + kv_bytes(context)
        smaller = [item for item in CONTEXT_CHOICES if item < context and size + kv_bytes(item) <= free] if free else []
        if free and need <= free:
            verdict, detail = "fits", f"Fits at {context:,} tokens."
        elif smaller:
            verdict, detail = "fits_smaller", f"Fits at {max(smaller):,} tokens, not at {context:,}."
        else:
            verdict, detail = "no_fit", "Does not fit at any offered context."
        row.update(
            needs_bytes=need,
            verdict=verdict,
            fits_context=max(smaller) if (not (free and need <= free) and smaller) else None,
            detail=detail,
        )
        result.append(row)
    return result


def fit_status(rows: Iterable[dict[str, Any]], quant: str | None, context: int, free_mib: int, card_name: str | None = None) -> dict[str, Any]:
    """The shared fit verdict, with the real shortfall when it does not fit."""

    options = list(rows)
    chosen = next((row for row in options if str(row.get("label")) == str(quant)), None) or {}
    free = int(free_mib or 0) * 1_048_576
    label = str(chosen.get("label") or quant or "the chosen quant")
    if not chosen.get("built") or chosen.get("bytes") is None:
        return {
            "ok": False,
            "detail": f"{label} has no file yet, so its memory cannot be measured.",
            "action": "Build that quant, or choose a quant that exists.",
            "status": "not_built",
        }
    size = int(chosen.get("bytes") or 0)
    # Recompute at this call's context.  The row's needs_bytes is the table's
    # default-context value and must not decide a 32,768-token check.
    need = size + kv_bytes(context)
    if free and need <= free:
        return {
            "ok": True,
            "detail": f"{label} at {context:,} tokens needs {human_bytes(need)} ({human_bytes(size)} file + {human_bytes(kv_bytes(context))} KV estimate). {card_name or 'The card'} has {human_bytes(free)} free. Fits.",
            "action": "",
            "status": "fits",
        }
    if not free:
        return {
            "ok": False,
            "detail": f"{label} at {context:,} tokens needs {human_bytes(need)}; the card's free memory was not read.",
            "action": "Fix PyTorch with CUDA first, then run the check again.",
            "status": "unknown",
        }
    short = need - free
    alternatives = sorted(
        (row for row in options if row.get("built") and row.get("label") != label and row.get("verdict") in {"fits", "fits_smaller"}),
        key=lambda row: int(row.get("bytes") or 0),
    )
    smaller = [item for item in CONTEXT_CHOICES if int(size) + kv_bytes(item) <= free]
    parts: list[str] = []
    if smaller:
        parts.append(f"Choose {max(smaller):,} tokens with {label}; it fits.")
    if alternatives:
        alternative = alternatives[0]
        parts.append(f"Or choose {alternative['label']} at {int(alternative.get('fits_context') or context):,} tokens; it fits.")
    if not parts:
        parts.append("No built quant fits this card at any offered context. Use a card with more free memory, or add a smaller quant file.")
    return {
        "ok": False,
        "detail": f"{label} at {context:,} tokens needs {human_bytes(need)} ({human_bytes(size)} file + {human_bytes(kv_bytes(context))} KV estimate). {card_name or 'The card'} has {human_bytes(free)} free; short by {human_bytes(short)}.",
        "action": " ".join(parts),
        "status": "does_not_fit",
    }


def check_rows(
    *,
    system: str,
    system_ok: bool,
    system_detail: str,
    python_ok: bool,
    python_detail: str,
    venv_ok: bool,
    venv_detail: str,
    packages_ok: bool,
    packages_detail: str,
    torch_ok: bool,
    torch_detail: str,
    torch_action: str,
    card_ok: bool,
    card_detail: str,
    card_action: str,
    base_ok: bool,
    base_detail: str,
    base_action: str,
    model_ok: bool,
    model_detail: str,
    model_action: str,
    fit_ok: bool,
    fit_detail: str,
    fit_action: str,
    project_free: int,
    project_label: str,
    model_free: int,
    model_label: str,
    folder_ok: bool,
    folder_detail: str,
    store_ok: bool,
    store_detail: str,
    store_action: str,
    port: int,
    port_ok: bool,
    port_detail: str,
) -> list[dict[str, Any]]:
    """The one ordered check list.  Both surfaces render these rows."""

    def row(key: str, label: str, ok: bool, detail: str, action: str = "") -> dict[str, Any]:
        return {
            "key": key,
            "label": label,
            "ok": bool(ok),
            "state": "found" if ok else "missing",
            "detail": detail,
            "action": "" if ok else action,
        }

    port_detail = port_detail[:1].upper() + port_detail[1:] if port_detail else port_detail
    return [
        row("os", "Windows or Linux", system_ok, system_detail, "Use Windows 10/11 or a current Linux distribution."),
        row("python", "Python 3.12+", python_ok, python_detail, "Install Python 3.12 or newer, then run the check again."),
        row("venv", "Local Python environment", venv_ok, venv_detail, "Create the local .venv, then run the check again."),
        row("packages", "Web packages", packages_ok, packages_detail, "Install the web packages in the local environment, then run the check again."),
        row("torch", "PyTorch with CUDA", torch_ok, torch_detail, torch_action),
        row("card", "NVIDIA card", card_ok, card_detail, card_action),
        row("base", "Base folder", base_ok, base_detail, base_action),
        row("model", "Model files", model_ok, model_detail, model_action),
        row("fit", "Quant fit", fit_ok, fit_detail, fit_action),
        row("disk_project", "Project drive space", project_free >= MIN_FREE, project_label, f"Free at least {human_bytes(MIN_FREE)}, then run the check again."),
        row("disk_model", "Model drive space", model_free >= MIN_FREE, model_label, "Free space on the model drive, then run the check again."),
        row("folder_space", "Chosen folder space", folder_ok, folder_detail, "Free space on the chosen folder drives, then run the check again."),
        row("store", "Memory store", store_ok, store_detail, store_action),
        row("port", f"Local port {port}", port_ok, port_detail, f"Stop the program on port {port}, or choose another local site port, then run the check again."),
    ]


def wire_check_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the shared order and never drop a key silently."""

    by_key = {str(row.get("key")): row for row in rows}
    return [by_key[key] for key in CHECK_ORDER if key in by_key]

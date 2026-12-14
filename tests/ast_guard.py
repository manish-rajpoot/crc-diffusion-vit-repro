"""AST-based guard: no pretrained weights, no external model files, no CPU fallback.

``violations(source, filename)`` returns a list of human-readable findings. Rules:

- keyword ``pretrained*=<anything but False/None>`` and ``weights=<anything but None>`` are refused
  (``weights=None`` and ``weights_only=...`` are fine);
- hub/pretrained helpers (``from_pretrained``, ``hf_hub_download``, ``snapshot_download``, ...) are refused
  as calls and as imports; so are torchvision ``*_Weights`` enums;
- deserialisers (``torch.jit.load``, ``torch.hub.load``, ``pickle``, ``safetensors``, ``joblib``, ...) are refused
  everywhere; ``torch.load`` (with ``weights_only=True``) and ``load_state_dict`` are allowed only in the
  single loader module ``checkpoint.py``;
- dynamic escapes (``eval``, ``exec``, ``__import__``, ``import_module``, non-constant ``getattr``) are refused;
- ``"cpu"`` as a device is refused; in model and training code (``CPU_FREE_MODULES``) ANY ``"cpu"`` string
  constant is refused, so a fallback via ``'cuda' if ... else 'cpu'`` or a variable holding ``'cpu'`` is caught;
- ``load_state_dict`` is refused outside ``checkpoint.py`` in any form: call, attribute access (an alias such as
  ``f = m.load_state_dict``), bare name or string constant;
- network modules (``urllib.request``, ``requests``, ``httpx``, ...) and ``urlretrieve``/``urlopen`` are refused
  outside ``NETWORK_MODULES``;
- external pretrained evaluation networks (``pytorch_fid``, ...) may be imported only in ``EVAL_TOOL_MODULE``,
  and that module may be imported only by ``EVAL_TOOL_IMPORTERS`` (never by training or model code);
- the external ImageNet reference (decision 47) lives only in ``REFERENCE_MODULE``: there, and only there, ``timm`` /
  ``huggingface_hub`` imports and ``pretrained=True`` are allowed; that module may be imported only by
  ``REFERENCE_IMPORTERS`` (the arm-A script). Every other rule still applies inside it.
"""
from __future__ import annotations

import ast

LOADER_MODULE = "checkpoint.py"
NETWORK_MODULES = {"acquire.py", "remote_zip.py", "evaluation_tools.py"}
NETWORK_IMPORTS = {"urllib.request", "urllib3", "requests", "httpx", "http.client", "aiohttp", "socket"}
NETWORK_CALLS = {"urlretrieve", "urlopen"}
EVAL_TOOL_MODULE = "evaluation_tools.py"
EVAL_TOOL_IMPORTS = {"pytorch_fid", "torchmetrics", "torch_fidelity", "cleanfid"}
EVAL_TOOL_IMPORTERS = {"s4_fid.py", "s5_eval_checkpoint.py", "s6_sweep.py", "s7_make_pool.py"}
REFERENCE_MODULE = "reference_arms.py"
REFERENCE_IMPORTS = {"timm", "huggingface_hub"}
REFERENCE_IMPORTERS = {"s9_imagenet_reference.py", "s11_test_eval.py"}
CPU_FREE_MODULES = {"models.py", "train.py", "generator.py", "sampling.py", "data.py", "checkpoint.py", "device.py",
                    "s3_train_classifier.py", "s3_baseline_sweep.py", "s4_train_generator.py", "s4_sample.py",
                    "s4_label_fidelity.py", "s4_pilot.py", "s5_eval_checkpoint.py",
                    "s5_run_generator.py", "segments.py", "s6_sweep.py", "sweep.py",
                    "s7_sampling_bench.py", "s7_diag.py", "s7_make_pool.py", "pool.py",
                    "s8_train_arm.py", "s8_run_arms.py", "s8_loader_benchmark.py", "s8_reuse_baseline.py",
                    "finetune.py", "reference_arms.py", "s9_finetune.py", "s9_train_control.py",
                    "s9_imagenet_reference.py", "s9_run_queue.py", "added_data.py",
                    "s11_train_real64.py", "gate_b.py", "exploratory.py", "s11_test_eval.py", "s11_exploratory.py",
                    "s11_freeze.py", "s11_run_queue.py"}
STATE_DICT_NAMES = {"load_state_dict", "_load_from_state_dict"}
BANNED_MODULES = {"pickle", "_pickle", "cPickle", "dill", "joblib", "cloudpickle", "shelve", "marshal", "timm",
                  "huggingface_hub", "safetensors", "transformers", "open_clip", "torch.hub", "torch.jit",
                  "torch.utils.model_zoo", "importlib"}
BANNED_CALLS = {"from_pretrained", "hf_hub_download", "snapshot_download", "load_state_dict_from_url",
                "download_url_to_file", "cached_download", "cached_file", "from_single_file", "load_lora_weights",
                "load_attn_procs", "load_file", "load_model", "safe_open", "load_url", "eval_legacy", "__import__",
                "import_module", "exec", "Unpickler"}
LOADER_ONLY_CALLS = {"load_state_dict"}
DESERIALISER_ROOTS = {"torch", "pickle", "_pickle", "dill", "joblib", "cloudpickle", "safetensors", "marshal"}
DESERIALISER_ATTRS = {"load", "loads", "load_file", "Unpickler"}


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _banned_module(name: str) -> bool:
    return any(name == b or name.startswith(b + ".") for b in BANNED_MODULES)


def _const(node, *values) -> bool:
    return isinstance(node, ast.Constant) and any(node.value is v or (isinstance(v, str) and node.value == v) for v in values)


def _is_module(name: str, banned) -> bool:
    return any(name == b or name.startswith(b + ".") for b in banned)


def violations(source: str, filename: str) -> list[str]:
    tree = ast.parse(source, filename)
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    is_loader = base == LOADER_MODULE
    network_ok, eval_ok = base in NETWORK_MODULES, base == EVAL_TOOL_MODULE
    is_reference = base == REFERENCE_MODULE

    def banned(name: str) -> bool:
        return _banned_module(name) and not (is_reference and _is_module(name, REFERENCE_IMPORTS))
    alias, out = {}, []

    def flag(node, msg):
        out.append(f"{filename}:{getattr(node, 'lineno', 0)}: {msg}")

    current = [None]

    def _check_import(name, node=None):
        node = node or current[0]
        if _is_module(name, NETWORK_IMPORTS) and not network_ok:
            flag(node, f"network module '{name}' outside {sorted(NETWORK_MODULES)}")
        if _is_module(name, EVAL_TOOL_IMPORTS) and not eval_ok:
            flag(node, f"external evaluation network '{name}' outside {EVAL_TOOL_MODULE}")
        if name.rsplit(".", 1)[-1] == EVAL_TOOL_MODULE[:-3] and base not in EVAL_TOOL_IMPORTERS:
            flag(node, f"import of '{name}' (evaluation tool) outside {sorted(EVAL_TOOL_IMPORTERS)}")
        if name.rsplit(".", 1)[-1] in NETWORK_CALLS and not network_ok:
            flag(node, f"import of '{name}' outside {sorted(NETWORK_MODULES)}")
        if name.rsplit(".", 1)[-1] == REFERENCE_MODULE[:-3] and base not in REFERENCE_IMPORTERS:
            flag(node, f"import of '{name}' (external reference) outside {sorted(REFERENCE_IMPORTERS)}")

    for node in ast.walk(tree):
        current[0] = node
        if isinstance(node, ast.Import):
            for a in node.names:
                alias[(a.asname or a.name).split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                if banned(a.name):
                    flag(node, f"import of '{a.name}'")
                _check_import(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if banned(mod):
                flag(node, f"import from '{mod}'")
            _check_import(mod)
            for a in node.names:
                full = f"{mod}.{a.name}"
                _check_import(full, node)
                if a.name in STATE_DICT_NAMES and not is_loader:
                    flag(node, f"import of '{full}' outside {LOADER_MODULE}")
                alias[a.asname or a.name] = full
                if banned(full) or a.name in BANNED_CALLS or a.name.endswith("_Weights"):
                    flag(node, f"import of '{full}'")
                if a.name in LOADER_ONLY_CALLS | {"load"} and mod.split(".")[0] in DESERIALISER_ROOTS and not is_loader:
                    flag(node, f"import of '{full}' outside {LOADER_MODULE}")

    def resolve(dotted: str) -> str:
        head, _, rest = dotted.partition(".")
        head = alias.get(head, head)
        return f"{head}.{rest}" if rest else head

    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Name)):
            name = node.attr if isinstance(node, ast.Attribute) else node.id
            if name.endswith("_Weights"):
                flag(node, f"pretrained weight enum '{name}'")
            if name in STATE_DICT_NAMES and not is_loader:
                flag(node, f"'{name}' referenced outside {LOADER_MODULE} (alias or call)")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value.strip().lower()
            if node.value in STATE_DICT_NAMES and not is_loader:
                flag(node, f"string '{node.value}' outside {LOADER_MODULE}")
            if base in CPU_FREE_MODULES and (v == "cpu" or v.startswith("cpu:")):
                flag(node, "'cpu' string constant in model/training code (CPU fallback)")
        if not isinstance(node, ast.Call):
            continue
        raw = _dotted(node.func)
        full = resolve(raw) if raw else None
        last = full.rsplit(".", 1)[-1] if full else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        root = full.split(".")[0] if full else None

        if last in BANNED_CALLS:
            flag(node, f"call to '{full or last}'")
        if last in NETWORK_CALLS and not network_ok:
            flag(node, f"network call '{full or last}' outside {sorted(NETWORK_MODULES)}")
        if last == "eval" and full == "eval":
            flag(node, "call to builtin eval")
        if full == "getattr" and not (len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)):
            flag(node, "getattr with a non-constant attribute name")
        if full == "getattr" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and (
                node.args[1].value in BANNED_CALLS | LOADER_ONLY_CALLS | DESERIALISER_ATTRS):
            flag(node, f"getattr(..., '{node.args[1].value}')")
        if last in LOADER_ONLY_CALLS and not is_loader:
            flag(node, f"'{last}' outside {LOADER_MODULE}")
        if last in DESERIALISER_ATTRS and root in DESERIALISER_ROOTS:
            if full == "torch.load" and is_loader:
                if not any(k.arg == "weights_only" and _const(k.value, True) for k in node.keywords):
                    flag(node, "torch.load without weights_only=True")
            else:
                flag(node, f"deserialiser '{full}'" + ("" if is_loader else f" outside {LOADER_MODULE}"))
        if root in ("np", "numpy") and last == "load" and any(
                k.arg == "allow_pickle" and not _const(k.value, False) for k in node.keywords):
            flag(node, "numpy load with allow_pickle")

        for k in node.keywords:
            if k.arg and k.arg.startswith("pretrained") and not _const(k.value, False, None) and not (
                    is_reference and k.arg == "pretrained" and _const(k.value, True)):
                flag(node, f"keyword {k.arg}=<not False>")
            if k.arg == "weights" and not _const(k.value, None):
                flag(node, "keyword weights=<not None>")
            if k.arg in ("device", "map_location") and _const(k.value, "cpu"):
                flag(node, f"CPU device ({k.arg}='cpu')")
        if last in ("device", "to") and node.args and _const(node.args[0], "cpu"):
            flag(node, f"CPU device ({last}('cpu'))")
    return out

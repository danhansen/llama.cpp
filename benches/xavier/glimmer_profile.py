"""Balanced Glimmer text inference on one 32 GB Xavier.

The CLI owns model and cache choices. The CUDA backend owns eligibility
checks. Launches outside the Xavier client do not inherit these defaults.
"""
from dataclasses import dataclass
import hashlib
import os
import re
import subprocess
from pathlib import Path

TARGET = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT = "dflash-" + TARGET

# Mask 7 enables activation corrections in all three reduction-width buckets.
# Small batches and resident weights have separate dispatch thresholds.
BALANCED = {
    "GGML_CUDA_SM72_BF": "2",
    "GGML_CUDA_SM72_DA8": "32",
    "GGML_CUDA_SM72_DA8_MAX": "128",
    "GGML_CUDA_SM72_DA8_WIDE": "256",
    "GGML_CUDA_SM72_DQ4": "1",
    "GGML_CUDA_SM72_GLU4": "1",
    "GGML_CUDA_SM72_GQA": "4",
    "GGML_CUDA_SM72_IMMUTABLE_MIB": "64",
    "GGML_CUDA_SM72_LT8": "2",
    "GGML_CUDA_SM72_LT8_EPILOGUE": "1",
    "GGML_CUDA_SM72_LT8_GLU": "1",
    "GGML_CUDA_SM72_LT8_MIN": "129",
    "GGML_CUDA_SM72_LT8_OUTLIERS": "7",
    "GGML_CUDA_SM72_PARTIAL_KV": "8192",
    "GGML_CUDA_SM72_Q4_ACC": "3",
    "GGML_CUDA_SM72_RESIDENT_CHUNKS": "1",
    "GGML_CUDA_SM72_RESIDENT_MIB": "120",
    "GGML_CUDA_SM72_RESIDENT_VECTOR": "1",
    "GGML_CUDA_SM72_RMS": "2",
    "GGML_CUDA_SM72_RMS_TAIL": "1",
    "GGML_CUDA_SM72_SWIZZLE": "1",
    "GGML_CUDA_SM72_WINDOW": "1",
    "LLAMA_GREEDY_PATH": "5",
}

# The 15-position DFlash2 head uses a verification tree with at most 12 leaves.
DRAFT_SETTINGS = {
    "GGML_CUDA_SM72_TOP_K_GROUPS": "1",
    "GGML_CUDA_SM72_VERIFY_KIND": "2",
    "GGML_CUDA_SM72_VERIFY_MIB": "704",
    "GGML_CUDA_SM72_VERIFY_PAIR": "1",
    "GGML_CUDA_SM72_VERIFY_SPLIT_K": "1",
    "GGML_CUDA_SM72_VERIFY_SWIGLU": "1",
    "GGML_CUDA_SM72_VERIFY_WINDOW": "1",
    "LLAMA_DFLASH_PROPOSAL": "1",
    "LLAMA_DFLASH_SEPARATE_RESERVE": "1",
    "LLAMA_DFLASH_TREE": "12",
    "LLAMA_DFLASH_TREE_BIAS": "0",
    "LLAMA_DFLASH_TREE_TEMP": "1.75",
    "LLAMA_SWA_SHARED_PREFIX": "1",
}

# Only full-context target layers use Q4_1. Rolling and draft KV stay F16.
PACKED = {
    "GGML_CUDA_SM72_Q4_KV": "3",
    "GGML_CUDA_SM72_Q4_SHORT_KV": "1024",
    "LLAMA_ATTN_ROT_DISABLE": "1",
    "LLAMA_SWA_CACHE_F16": "1",
}

KNOBS = ("GGML_CUDA_SM72_", "LLAMA_DFLASH_", "LLAMA_GREEDY_PATH", "LLAMA_SWA_",
         "LLAMA_ATTN_ROT_DISABLE", "LLAMA_XAVIER_GLIMMER_")


def xavier():
    try:
        compatible = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
    except OSError:
        return False
    return b"nvidia,tegra194" in compatible


@dataclass(frozen=True)
class Profile:
    batch: int
    env: dict
    args: tuple
    name: str


def check_bank_environment(environ, model):
    # The provider binds precompiled projections to the verified local GGUF.
    # Secondary model sources can redirect the load after the identity check.
    sources = ("LLAMA_ARG_HF_REPO", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_DOCKER_REPO",
               "LLAMA_ARG_MODELS_PRESET", "LLAMA_ARG_MODELS_DIR")
    conflicts = [key for key in sources if environ.get(key)]
    # --shard appends to -m. A repeated path is deduplicated by get_paths().
    shard = environ.get("LLAMA_ARG_SHARD")
    if shard is not None and (shard != str(model) or "," in shard or '"' in shard):
        conflicts.append("LLAMA_ARG_SHARD")

    # -ngl does not reset explicit placement overrides. Splitting the
    # transformer across backends prevents a complete provider transaction.
    if environ.get("LLAMA_ARG_DEVICE", "CUDA0").lower() != "cuda0":
        conflicts.append("LLAMA_ARG_DEVICE")
    if not re.fullmatch(r"[+-]?0+", environ.get("LLAMA_ARG_N_CPU_FFN", "0").strip()):
        conflicts.append("LLAMA_ARG_N_CPU_FFN")
    overrides = environ.get("LLAMA_ARG_OVERRIDE_TENSOR", "")
    if overrides and any(item.partition("=")[2] != "CUDA0" for item in overrides.split(",")):
        conflicts.append("LLAMA_ARG_OVERRIDE_TENSOR")
    # common_arg::get_value_from_env treats even NO_KV_OFFLOAD=0 as disabling.
    if "LLAMA_ARG_NO_KV_OFFLOAD" in environ:
        conflicts.append("LLAMA_ARG_NO_KV_OFFLOAD")
    elif environ.get("LLAMA_ARG_KV_OFFLOAD") in ("0", "off", "false", "disabled"):
        conflicts.append("LLAMA_ARG_KV_OFFLOAD")

    # Only take the normal single-stream path with fusion enabled. Accept
    # an explicit zero too. Do not guess at malformed C-style numeric flags.
    for key in ("GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_GRAPH_OPT"):
        if environ.get(key, "0").strip() != "0":
            conflicts.append(key)
    if conflicts:
        raise ValueError("Unset settings incompatible with --dla-dir: " + ", ".join(conflicts))


def select(args, environ=None, board=None):
    """Resolve defaults once, before server argument construction or spawn."""
    environ = os.environ if environ is None else environ
    short = getattr(args, "dla_short", False)
    if short and (not args.dla_dir or args.dla_layers not in (None, 28)):
        raise ValueError("--dla-short requires --dla-dir and the 28-layer bank")
    if environ.get("LLAMA_XAVIER_GLIMMER_DLA"):
        raise ValueError("Unset raw Glimmer DLA settings and use --dla-dir for a verified bank")
    preset = args.preset
    overrides = sorted(k for k in environ if k.startswith(KNOBS))
    tuning = args.dla_dir is not None or args.global_kv != "auto"
    if preset == "auto":
        compatible = (args.model.name == TARGET and not args.mmproj and
                      (not args.draft or (args.draft.name == DRAFT and args.draft_tokens == 15)))
        use = (xavier() if board is None else board) and compatible and not overrides
        preset = "balanced" if tuning or use else "manual"
    if preset == "manual":
        if tuning or args.dla_layers is not None:
            raise ValueError("Cache and DLA options require the balanced preset")
        return Profile(args.batch or 512, {}, (), preset)
    if overrides:
        raise ValueError("Use --preset manual or unset existing tuning: " + ", ".join(overrides))
    if args.mmproj:
        raise ValueError("The balanced preset supports text only")
    if args.draft and args.draft_tokens != 15:
        raise ValueError("Balanced DFlash2 needs 15 draft positions. Use --preset manual for other lengths.")
    if args.dla_layers is not None and not args.dla_dir:
        raise ValueError("--dla-layers requires --dla-dir")

    batch = args.batch or 2048
    env = BALANCED.copy()
    extra = []
    if args.draft:
        env.update(DRAFT_SETTINGS)
        extra += ["--spec-draft-n-ubatch", str(batch), "-ctkd", "f16", "-ctvd", "f16"]
    # Keep precision stable when a caller enlarges the context. Packed
    # global KV is an explicit capacity tradeoff, including at 128K.
    kv = "f16" if args.global_kv == "auto" else args.global_kv
    if kv == "q4_1":
        env.update(PACKED)
    extra += ["-ctk", kv, "-ctv", kv]
    if args.dla_dir:
        check_bank_environment(environ, args.model)
        if batch != 2048:
            raise ValueError("The DLA programs require a 2048-token microbatch")
        layers = args.dla_layers or 28
        if short:
            env.update(LLAMA_XAVIER_GLIMMER_SHORT=str(layers), XAVIER_DLA_SHARE_CONSTANTS="1")
        env.update(LLAMA_XAVIER_GLIMMER_DLA=str(args.dla_dir.resolve()),
                   LLAMA_XAVIER_GLIMMER_MODEL=str(args.model.resolve()),
                   LLAMA_XAVIER_GLIMMER_BANK=str(layers))
    return Profile(batch, env, tuple(extra), preset)

# Byte identities of the reference target and the two tested compiler
# outputs. The caller supplies immutable, trusted local files. A hash can
# detect a different build or a stale scale, not establish its provenance.
TARGET_SHA = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
BANK_SHA = {
    28: "5a819f5215a934d4442c6a918fdf90d8439c20d174d7433e27214c53e2d7b0c8",
    39: "81e80b53457c2d960ace32e4c0db49beb247f17e80570c84aaf4b2d01b6c66b0",
}
SHORT_SHA = "215e1b9bf3cc5dd58b2a714870f38cbc7acf72b252773e8ec6e23b6452cf6250"


def expansion_assets(layers, tokens):
    start = 8 + (39 - layers) // 2
    for layer in range(start, start + layers):
        for part in range(4):
            for side in ("up", "gate"):
                name = f"tiles/L{layer}-M8192-N{tokens}-W64-P4-U1.25-G1.25-{part}-{side}.dla"
                yield "layout/tight/" + name
                yield name + ".gain"


def assets(layers):
    """Enumerate every file consumed by the native Glimmer adapter."""
    if layers not in (28, 39):
        raise ValueError("Expected 28 or 39 expansion layers")
    yield from expansion_assets(layers, 2048)
    for layer in (0, 1, 12, 24, 31, 37, 50):
        for part in range(12):
            for core in range(2):
                name = f"down/L{layer}-M1152-N2048-W64-P12-X0.625-{part}-{core}.dla"
                yield "layout/tight/" + name
                yield name + ".gain"
    for layer in range(51):
        yield f"equal_gate/L{layer}.factor"
        for part in range(4):
            name = f"equal_gate/L{layer}-P{part}.dla"
            yield "attn-layout/tight/" + name
            yield name + ".gain"


def bank_id(layers, digest, *, short=False):
    result = hashlib.sha256()
    for name in (expansion_assets(layers, 1024) if short else assets(layers)):
        result.update(f"{digest(name)}  {name}\n".encode("ascii"))
    return result.hexdigest()


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def verify_provider(server):
    """Ask the actual server/backend pair before hashing or loading a model."""
    try:
        result = subprocess.run([str(server), "--log-disable", "--list-devices"], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Timeout checking CUDA device support") from exc
    if result.returncode or b"CUDA graph provider: glimmer-dla-v1" not in result.stdout.splitlines():
        raise ValueError("DLA requires one SM72 GPU and a server built with -DLLAMA_XAVIER_DLA=ON")


def verify_assets(model, path, layers, *, short=False):
    if not path.is_dir() or not model.is_file():
        raise ValueError("Missing target GGUF or DLA directory")
    if sha256(model) != TARGET_SHA:
        raise ValueError("DLA weights do not match the reference target")
    if bank_id(layers, lambda name: sha256(path / name)) != BANK_SHA[layers]:
        raise ValueError("DLA program or scale mismatch for this bank")
    if short and (layers != 28 or bank_id(layers, lambda name: sha256(path / name), short=True) != SHORT_SHA):
        raise ValueError("DLA program or scale mismatch for the 1024-token expansion bank")

"""Host checks for the local Xavier preset. Never launch an inference server."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import glimmer_profile as settings
import muse_chat


def options(**kwargs):
    args = dict(server=Path("llama-server"), context=32768, batch=None, model=Path(settings.TARGET),
                draft=Path(settings.DRAFT), draft_tokens=15, mmproj=None, chat=False, preset="auto",
                effort="low", global_kv="auto", dla_dir=None, dla_layers=None)
    args.update(kwargs)
    return SimpleNamespace(**args)


def launch(**kwargs):
    args = options(**kwargs)
    args.profile = settings.select(args, {}, True)
    args.batch = args.profile.batch
    return args.profile.env, muse_chat.command(args, "private.sock")


class Preset(unittest.TestCase):
    def test_short_expansion(self):
        for opts in ({}, {"dla_dir": Path("bank"), "dla_layers": 39}):
            with self.assertRaisesRegex(ValueError, "28-layer"):
                launch(dla_short=True, **opts)
        env, argv = launch(dla_short=True, dla_dir=Path("bank"))
        self.assertEqual(env["LLAMA_XAVIER_GLIMMER_SHORT"], "28")
        self.assertEqual(env["XAVIER_DLA_SHARE_CONSTANTS"], "1")
        self.assertEqual(argv[argv.index("-ub")+1], "2048")
        self.assertNotIn("LLAMA_XAVIER_GLIMMER_SHORT", launch(dla_dir=Path("bank"))[0])
        names = list(settings.expansion_assets(28, 1024))
        self.assertEqual(len(set(names)), 448)
        self.assertTrue(all("-N1024-" in name for name in names))
        self.assertFalse(set(names).intersection(settings.assets(28)))
        with patch.object(settings, "sha256", return_value=settings.TARGET_SHA), \
             patch.object(settings, "bank_id", side_effect=[settings.BANK_SHA[28], "wrong"]), \
             patch.object(Path, "is_file", return_value=True), patch.object(Path, "is_dir", return_value=True):
            with self.assertRaisesRegex(ValueError, "1024-token"):
                settings.verify_assets(Path("model"), Path("bank"), 28, short=True)

    def test_draft(self):
        env, argv = launch(global_kv="f16")
        self.assertNotIn("--backend-sampling", argv)
        self.assertEqual(argv[argv.index("-ctk") + 1], "f16")
        self.assertEqual(argv[argv.index("--spec-draft-n-ubatch") + 1], "2048")
        self.assertEqual(argv[argv.index("-ub") + 1], "2048")
        self.assertEqual(env["GGML_CUDA_SM72_LT8_OUTLIERS"], "7")
        self.assertEqual(env["LLAMA_DFLASH_TREE"], "12")
        self.assertEqual(env["LLAMA_DFLASH_PROPOSAL"], "1")
        self.assertEqual(env["GGML_CUDA_SM72_VERIFY_MIB"], "704")
        self.assertFalse(set(settings.PACKED).intersection(env))

    def test_default_precision(self):
        for ctx in (32768, 65536, 131072, 131584):
            for draft in (None, Path(settings.DRAFT)):
                with self.subTest(context=ctx, draft=draft):
                    env, argv = launch(context=ctx, draft=draft)
                    self.assertFalse(set(settings.PACKED).intersection(env))
                    flags = ("-ctk", "-ctv") + (("-ctkd", "-ctvd") if draft else ())
                    for flag in flags:
                        self.assertEqual(argv.count(flag), 1)
                        self.assertEqual(argv[argv.index(flag) + 1], "f16")
        for layers in (28, 39):
            _, argv = launch(context=131584, dla_dir=Path("bank"), dla_layers=layers)
            self.assertEqual(argv[argv.index("-ctk") + 1], "f16")

    def test_mixed_cache(self):
        env, argv = launch(global_kv="q4_1", context=131584)
        self.assertEqual(env["LLAMA_SWA_CACHE_F16"], "1")
        self.assertEqual(env["GGML_CUDA_SM72_Q4_KV"], "3")
        for key in ("-ctk", "-ctv", "-ctkd", "-ctvd"):
            self.assertEqual(argv.count(key), 1)
            self.assertEqual(argv[argv.index(key) + 1], "f16" if key.endswith("d") else "q4_1")

    def test_direct(self):
        env, argv = launch(draft=None)
        self.assertFalse(set(settings.DRAFT_SETTINGS).intersection(env))
        self.assertNotIn("--spec-type", argv)
        self.assertNotIn("-md", argv)
        self.assertNotIn("--backend-sampling", argv)
        self.assertEqual(env["LLAMA_GREEDY_PATH"], "5")

    @patch.dict(muse_chat.os.environ, {"LLAMA_DFLASH_TREE": "0"}, clear=True)
    def test_legacy_scoring_scripts(self):
        # check_registry, muse_answers and muse_workbook never parse a preset.
        args = SimpleNamespace(server=Path("llama-server"), model=Path(settings.TARGET),
                               draft=None, batch=512, chat=False, effort="low")
        with patch.object(muse_chat.subprocess, "Popen", side_effect=OSError("stub")) as popen:
            with self.assertRaisesRegex(OSError, "stub"):
                with muse_chat.serve(args):
                    self.fail("unexpected server")
        self.assertEqual(popen.call_args.kwargs["env"], {"LLAMA_DFLASH_TREE": "0"})
        self.assertIn("--backend-sampling", popen.call_args.args[0])
        args.profile = settings.select(options(), {}, True)
        self.assertEqual(muse_chat.environment(args)["LLAMA_DFLASH_TREE"], "12")
        self.assertEqual(muse_chat.os.environ["LLAMA_DFLASH_TREE"], "0")

    def test_manual(self):
        for args, board, env in [
            (options(), False, {}),
            (options(model=Path("other")), True, {}),
            (options(mmproj=Path("vision")), True, {}),
            (options(draft_tokens=4), True, {}),
            (options(), True, {"LLAMA_DFLASH_TREE": "0"}),
            (options(), True, {"GGML_CUDA_SM72_DQ4": "0"}),
        ]:
            self.assertEqual(settings.select(args, env, board), settings.Profile(512, {}, (), "manual"))

    def test_incompatible(self):
        for override in (dict(draft_tokens=3), dict(mmproj=Path("vision")), dict(dla_layers=28),
                         dict(dla_dir=Path("models"), batch=512)):
            with self.assertRaises(ValueError):
                settings.select(options(preset="balanced", **override), {}, True)
        with self.assertRaises(ValueError):
            settings.select(options(preset="balanced"), {"LLAMA_DFLASH_TREE": "1"}, True)

    def test_provider_environment(self):
        args = options(dla_dir=Path("bank"))
        for key, value in [("GGML_CUDA_DISABLE_FUSION", "-1"), ("GGML_CUDA_GRAPH_OPT", "01"),
                           ("GGML_CUDA_GRAPH_OPT", "1x"), ("LLAMA_ARG_MODEL_URL", "remote"),
                           ("LLAMA_ARG_HF_REPO", "other"), ("LLAMA_ARG_DOCKER_REPO", "other"),
                           ("LLAMA_ARG_MODELS_PRESET", "models.ini"), ("LLAMA_ARG_MODELS_DIR", "models")]:
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    settings.select(args, {key: value}, True)
        for mode in ("manual", "auto"):
            with self.assertRaisesRegex(ValueError, "--dla-dir"):
                settings.select(options(preset=mode), {"LLAMA_XAVIER_GLIMMER_DLA": "bank"}, True)
        env = {"GGML_CUDA_GRAPH_OPT": "0", "GGML_CUDA_DISABLE_FUSION": "0"}
        self.assertEqual(settings.select(args, env, True).env["LLAMA_XAVIER_GLIMMER_BANK"], "28")
        self.assertEqual(settings.select(options(), {"GGML_CUDA_GRAPH_OPT": "1"}, True).name, "balanced")

    def test_provider_placement(self):
        args = options(dla_dir=Path("bank"))
        for key, value in [("LLAMA_ARG_SHARD", "extra.gguf"), ("LLAMA_ARG_DEVICE", "none"),
                           ("LLAMA_ARG_N_CPU_FFN", "1"), ("LLAMA_ARG_NO_KV_OFFLOAD", "0"),
                           ("LLAMA_ARG_NO_KV_OFFLOAD", ""), ("LLAMA_ARG_KV_OFFLOAD", "disabled"),
                           ("LLAMA_ARG_OVERRIDE_TENSOR", "attn=CUDA0,ffn=CPU")]:
            with self.subTest(key=key, value=value):
                env = {key: value}
                with self.assertRaisesRegex(ValueError, key):
                    settings.select(args, env, True)
                for mode in ("manual", "balanced"):
                    self.assertEqual(settings.select(options(preset=mode), env, True).name, mode)
        env = {"LLAMA_ARG_DEVICE": "cuda0", "LLAMA_ARG_OVERRIDE_TENSOR": "attn=CUDA0,ffn=CUDA0",
               "LLAMA_ARG_N_CPU_FFN": "0", "LLAMA_ARG_SHARD": str(args.model),
               "LLAMA_ARG_KV_OFFLOAD": "enabled", "LLAMA_ARG_N_GPU_LAYERS": "0"}
        self.assertEqual(settings.select(args, env, True), settings.select(args, {}, True))
        env["LLAMA_ARG_NO_KV_OFFLOAD"] = "0"
        with self.assertRaisesRegex(ValueError, "LLAMA_ARG_NO_KV_OFFLOAD"):
            settings.select(args, env, True)

    def test_assets(self):
        for layers, count in ((28, 1243), (39, 1419)):
            env, argv = launch(dla_dir=Path("models"), dla_layers=layers)
            self.assertEqual(env["LLAMA_XAVIER_GLIMMER_BANK"], str(layers))
            self.assertTrue(Path(env["LLAMA_XAVIER_GLIMMER_DLA"]).is_absolute())
            files = list(settings.assets(layers))
            self.assertEqual(len(set(files)), count)
            self.assertEqual(len(files), count)
            self.assertTrue(all(not Path(f).is_absolute() and ".." not in f for f in files))
        self.assertTrue(set(settings.assets(28)).issubset(settings.assets(39)))

    @patch.object(settings.subprocess, "run")
    def test_dla_provider(self, run):
        server = Path("/opt/xavier/bin/llama-server")
        good = b"CUDA graph provider: glimmer-dla-v1\n"
        for message, status in [(b"", 0), (good, 1), (good.replace(b"v1", b"v12"), 0),
                                (b"warning: " + good, 0), (good.replace(b"CUDA", b"CPU"), 0)]:
            run.return_value = SimpleNamespace(stdout=message, returncode=status)
            with self.assertRaisesRegex(ValueError, "LLAMA_XAVIER_DLA"):
                settings.verify_provider(server)
        run.return_value = SimpleNamespace(stdout=good + b"Available devices:\n  CUDA0: Xavier\n", returncode=0)
        settings.verify_provider(server)
        self.assertEqual(run.call_args.args[0], [str(server), "--log-disable", "--list-devices"])
        self.assertEqual(run.call_args.kwargs["stderr"], settings.subprocess.PIPE)
        run.side_effect = settings.subprocess.TimeoutExpired("probe", 60)
        with self.assertRaisesRegex(ValueError, "Timeout"):
            settings.verify_provider(server)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            target = root / settings.TARGET
            target.write_bytes(b"wrong target")
            with self.assertRaisesRegex(ValueError, "reference target"):
                settings.verify_assets(target, root, 28)
            with patch.object(settings, "sha256", return_value=settings.TARGET_SHA):
                with self.assertRaisesRegex(ValueError, "program or scale mismatch"):
                    settings.verify_assets(target, root, 28)


if __name__ == "__main__":
    unittest.main()

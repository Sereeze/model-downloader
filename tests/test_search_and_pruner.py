"""Unit tests for 100% programmatic fuzzy search ranking and duplicate weight pruning."""

from __future__ import annotations

import unittest

from backend.providers.base import RemoteFileEntry, SearchCandidate
from backend.providers.batch_importer import parse_batch_queries
from backend.providers.file_selector import build_file_selection_plan
from backend.providers.search_aggregator import (
    compute_deterministic_fuzzy_score,
    normalize_query_tokens,
)


class TestSearchAndPruner(unittest.TestCase):
    def test_chinese_alias_and_param_ranking(self) -> None:
        raw = "千问 2.5 math 7b"
        norm_q, q_tokens, q_params = normalize_query_tokens(raw)
        self.assertIn("qwen", q_tokens)
        self.assertIn("7b", q_params)

        c_target = SearchCandidate(
            repo_id="Qwen/Qwen2.5-Math-7B-Instruct",
            display_name="Qwen/Qwen2.5-Math-7B-Instruct",
            author="Qwen",
            downloads=250000,
            available_sources=["modelscope", "hf-mirror"],
        )
        c_wrong_size = SearchCandidate(
            repo_id="Qwen/Qwen2.5-Math-1.5B-Instruct",
            display_name="Qwen/Qwen2.5-Math-1.5B-Instruct",
            author="Qwen",
            downloads=300000,
            available_sources=["modelscope", "hf-mirror"],
        )
        c_gguf_fork = SearchCandidate(
            repo_id="someuser/Qwen2.5-Math-7B-Instruct-GGUF",
            display_name="someuser/Qwen2.5-Math-7B-Instruct-GGUF",
            author="someuser",
            downloads=50000,
            available_sources=["hf-mirror"],
        )

        s_target = compute_deterministic_fuzzy_score(raw, norm_q, q_tokens, q_params, c_target)
        s_wrong_size = compute_deterministic_fuzzy_score(raw, norm_q, q_tokens, q_params, c_wrong_size)
        s_gguf = compute_deterministic_fuzzy_score(raw, norm_q, q_tokens, q_params, c_gguf_fork)

        self.assertGreater(s_target, s_wrong_size)
        self.assertGreater(s_target, s_gguf)

    def test_duplicate_bin_and_consolidated_weight_pruning(self) -> None:
        gb = 1024 * 1024 * 1024
        entries = [
            RemoteFileEntry("config.json", 1200, "a" * 64),
            RemoteFileEntry("tokenizer.json", 4500000, "b" * 64),
            RemoteFileEntry("README.md", 8500, ""),
            RemoteFileEntry("model.safetensors.index.json", 24000, ""),
            RemoteFileEntry("model-00001-of-00002.safetensors", 4 * gb, "1" * 64, is_lfs=True),
            RemoteFileEntry("model-00002-of-00002.safetensors", 3 * gb, "2" * 64, is_lfs=True),
            # Redundant copies in the exact same repository:
            RemoteFileEntry("pytorch_model.bin.index.json", 24000, ""),
            RemoteFileEntry("pytorch_model-00001-of-00002.bin", 4 * gb, "3" * 64, is_lfs=True),
            RemoteFileEntry("pytorch_model-00002-of-00002.bin", 3 * gb, "4" * 64, is_lfs=True),
            RemoteFileEntry("consolidated.safetensors", 7 * gb, "5" * 64, is_lfs=True),
            RemoteFileEntry("model-q4_k_m.gguf", 4 * gb, "6" * 64, is_lfs=True),
        ]
        index_json = {
            "weight_map": {
                "layers.0.weight": "model-00001-of-00002.safetensors",
                "layers.1.weight": "model-00002-of-00002.safetensors",
            }
        }
        # 1. Default policy='all' -> 100% of files selected (zero anxiety, zero omissions)
        plan_all = build_file_selection_plan(entries, index_json_payload=index_json)
        self.assertEqual(plan_all.policy, "all")
        self.assertEqual(plan_all.pruned_count, 0)
        self.assertEqual(plan_all.selected_count, len(entries))
        self.assertGreaterEqual(plan_all.dedup_candidate_bytes, 18 * gb)

        # 2. Optional policy='dedup_weights' -> prunes only provable duplicate whole-model weights
        plan = build_file_selection_plan(entries, index_json_payload=index_json, policy="dedup_weights")
        selected_paths = {f.rel_path for f in plan.files if f.selected}

        self.assertIn("config.json", selected_paths)
        self.assertIn("tokenizer.json", selected_paths)
        self.assertIn("model-00001-of-00002.safetensors", selected_paths)
        self.assertIn("model-00002-of-00002.safetensors", selected_paths)

        self.assertNotIn("pytorch_model-00001-of-00002.bin", selected_paths)
        self.assertNotIn("pytorch_model-00002-of-00002.bin", selected_paths)
        self.assertNotIn("consolidated.safetensors", selected_paths)
        self.assertNotIn("model-q4_k_m.gguf", selected_paths)
        # Saved 4 + 3 + 7 + 4 = 18 GB of duplicate weights!
        self.assertGreaterEqual(plan.pruned_bytes_saved, 18 * gb)

    def test_lora_adapter_base_model_detection(self) -> None:
        entries = [
            RemoteFileEntry("adapter_config.json", 850, ""),
            RemoteFileEntry("adapter_model.safetensors", 84 * 1024 * 1024, "c" * 64, is_lfs=True),
            RemoteFileEntry("adapter_model.bin", 84 * 1024 * 1024, "d" * 64, is_lfs=True),
        ]
        adapter_cfg = {"peft_type": "LORA", "base_model_name_or_path": "mistralai/Mistral-7B-v0.1"}
        plan = build_file_selection_plan(entries, adapter_config_payload=adapter_cfg, policy="dedup_weights")
        self.assertTrue(plan.is_lora_adapter)
        self.assertEqual(plan.lora_base_model, "mistralai/Mistral-7B-v0.1")
        selected = {f.rel_path for f in plan.files if f.selected}
        self.assertIn("adapter_model.safetensors", selected)
        self.assertNotIn("adapter_model.bin", selected)

    def test_standalone_auxiliary_submodules_preserved_while_true_duplicates_pruned(self) -> None:
        gb = 1024 * 1024 * 1024
        mb = 1024 * 1024
        entries = [
            RemoteFileEntry("config.json", 1400, ""),
            RemoteFileEntry("model.safetensors", 8 * gb, "1" * 64, is_lfs=True),
            # Standalone auxiliary heads/projectors with NO same-stem .safetensors -> MUST stay selected!
            RemoteFileEntry("mask_decoder.pt", 18 * mb, "2" * 64, is_lfs=True),
            RemoteFileEntry("mm_projector.bin", 42 * mb, "3" * 64, is_lfs=True),
            RemoteFileEntry("vae/vae.pt", 160 * mb, "4" * 64, is_lfs=True),
            # Same-stem duplicate where vision_tower.safetensors ALSO exists -> .pt MUST be pruned!
            RemoteFileEntry("vision_tower.safetensors", 600 * mb, "5" * 64, is_lfs=True),
            RemoteFileEntry("vision_tower.pt", 600 * mb, "6" * 64, is_lfs=True),
            # Legacy whole-model duplicate & training state -> MUST be pruned!
            RemoteFileEntry("pytorch_model.bin", 8 * gb, "7" * 64, is_lfs=True),
            RemoteFileEntry("optimizer.pt", 16 * gb, "8" * 64, is_lfs=True),
        ]
        plan = build_file_selection_plan(entries, policy="dedup_weights")
        selected = {f.rel_path for f in plan.files if f.selected}

        self.assertIn("model.safetensors", selected)
        self.assertIn("mask_decoder.pt", selected)
        self.assertIn("mm_projector.bin", selected)
        self.assertIn("vae/vae.pt", selected)
        self.assertIn("vision_tower.safetensors", selected)

        self.assertNotIn("vision_tower.pt", selected)
        self.assertNotIn("pytorch_model.bin", selected)
        self.assertNotIn("optimizer.pt", selected)

    def test_tencent_official_org_outranks_community_fork_without_score_ceiling_tie(self) -> None:
        raw = "WeVisOne-VL-4B"
        norm_q, q_tokens, q_params = normalize_query_tokens(raw)

        c_official = SearchCandidate(
            repo_id="tencent/WeVisOne-VL-4B",
            display_name="tencent/WeVisOne-VL-4B",
            author="tencent",
            downloads=180,
            available_sources=["hf-mirror"],
        )
        c_fork = SearchCandidate(
            repo_id="random-mirror/WeVisOne-VL-4B",
            display_name="random-mirror/WeVisOne-VL-4B",
            author="random-mirror",
            downloads=600,
            available_sources=["hf-mirror", "modelscope"],
        )

        s_official = compute_deterministic_fuzzy_score(raw, norm_q, q_tokens, q_params, c_official)
        s_fork = compute_deterministic_fuzzy_score(raw, norm_q, q_tokens, q_params, c_fork)
        self.assertGreater(s_official, s_fork)

        # Also verify Chinese alias "腾讯" normalizes to "tencent"
        _, cn_tokens, _ = normalize_query_tokens("腾讯 WeVisOne 4B")
        self.assertIn("tencent", cn_tokens)

    def test_parse_batch_queries_handles_mixed_formats_tables_and_urls(self) -> None:
        raw_input = """
        # 数学与医疗教师批量清单
        | 模型ID | 来源 | 链接 |
        | --- | --- | --- |
        | **LegalOne-8B** | CSHaitao | [https://huggingface.co/CSHaitao/LegalOne-8B](https://huggingface.co/CSHaitao/LegalOne-8B) |
        1. 千问 2.5 math 7b instruct
        2. HuatuoGPT-o1-7B, BioMistral-7B；TutorRL-7B
        https://hf-mirror.com/OpenDFM/ChemDFM-v2.0-14B
        LegalOne-8B
        """
        parsed = parse_batch_queries(raw_input)
        self.assertEqual(
            parsed,
            [
                "CSHaitao/LegalOne-8B",
                "千问 2.5 math 7b instruct",
                "HuatuoGPT-o1-7B",
                "BioMistral-7B",
                "TutorRL-7B",
                "OpenDFM/ChemDFM-v2.0-14B",
                "LegalOne-8B",
            ],
        )


if __name__ == "__main__":
    unittest.main()

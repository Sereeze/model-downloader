"""Default local staging JSON/CSV snapshot sink for the LedgerAdapter extension slot."""

from __future__ import annotations

import csv
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.config import DATA_DIR
from backend.ledger.adapter_base import (
    LedgerAdapter,
    RegisteredModelHint,
    StorageLocation,
    VerifiedModelRecord,
)


class LocalSnapshotLedgerAdapter(LedgerAdapter):
    """Persists verified download & offload records to JSON + CSV for effortless future ledger sync."""

    adapter_name = "local-staging-snapshot"

    def __init__(self, snapshot_dir: Path | None = None) -> None:
        self.snapshot_dir = Path(snapshot_dir or (DATA_DIR / "ledger_staging"))
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.snapshot_dir / "pending_master_ledger_records.json"
        self.csv_path = self.snapshot_dir / "pending_master_ledger_records.csv"
        self._lock = threading.Lock()

    def find_registered_models(self, query: str) -> list[RegisteredModelHint]:
        q = query.strip().lower()
        if not q:
            return []
        records = self._load_all()
        hints: list[RegisteredModelHint] = []
        for r in records:
            rid = str(r.get("repo_id") or "")
            if q in rid.lower():
                hints.append(RegisteredModelHint(repo_id=rid, display_name=rid))
        return hints

    def on_model_verified(self, record: VerifiedModelRecord) -> None:
        with self._lock:
            items = self._load_all()
            meta = record.metadata or {}
            entry = {
                "repo_id": record.repo_id,
                "commit_sha": record.commit_sha,
                "manifest_sha256": record.manifest_sha256,
                "size_gb": round(record.total_bytes / (1024**3), 3),
                "total_bytes": record.total_bytes,
                "availability_status": "COMPLETED_LOCAL",
                "local_path": record.local_path,
                "external_path": "",
                "external_volume_label": "",
                "external_volume_serial": "",
                "direct_bytes_used": record.direct_bytes_used,
                "vpn_bytes_used": record.vpn_bytes_used,
                "model_type": meta.get("model_type") or "",
                "architectures": meta.get("architectures") or [],
                "weight_kind": meta.get("weight_kind") or "full",
                "num_hidden_layers": meta.get("num_hidden_layers"),
                "hidden_size": meta.get("hidden_size"),
                "num_attention_heads": meta.get("num_attention_heads"),
                "num_key_value_heads": meta.get("num_key_value_heads"),
                "tensor_dtypes": meta.get("tensor_dtypes") or [],
                "measured_params_b": meta.get("measured_params_b"),
                "max_position_embeddings": meta.get("max_position_embeddings"),
                "license": meta.get("license") or "",
                "base_model_name_or_path": meta.get("base_model_name_or_path") or "",
                "verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "sync_to_master_ledger": "PENDING_SCHEMA_ALIGNMENT",
            }
            # Upsert by (repo_id, commit_sha)
            replaced = False
            for idx, existing in enumerate(items):
                if existing.get("repo_id") == record.repo_id and existing.get("commit_sha") == record.commit_sha:
                    items[idx] = entry
                    replaced = True
                    break
            if not replaced:
                items.append(entry)
            self._save_all(items)

    def on_model_relocated(self, repo_id: str, revision: str, new_location: StorageLocation) -> None:
        with self._lock:
            items = self._load_all()
            for item in items:
                if item.get("repo_id") == repo_id and (not revision or item.get("commit_sha", "").startswith(revision[:8])):
                    item["local_path"] = new_location.local_path
                    item["external_path"] = new_location.external_path
                    item["external_volume_label"] = new_location.volume_label
                    item["external_volume_serial"] = new_location.volume_serial
                    item["availability_status"] = (
                        "ARCHIVED_EXTERNAL" if new_location.mode == "MOVE" else "COMPLETED_LOCAL_AND_EXTERNAL"
                    )
                    item["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._save_all(items)

    def get_staging_records(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._load_all()

    def _load_all(self) -> list[dict[str, Any]]:
        if not self.json_path.exists():
            return []
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_all(self, items: list[dict[str, Any]]) -> None:
        tmp_json = self.json_path.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_json.replace(self.json_path)

        # Also export flat CSV for quick Excel/table viewing
        fieldnames = [
            "repo_id",
            "commit_sha",
            "manifest_sha256",
            "size_gb",
            "availability_status",
            "local_path",
            "external_path",
            "external_volume_label",
            "external_volume_serial",
            "model_type",
            "weight_kind",
            "num_hidden_layers",
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "measured_params_b",
            "license",
            "direct_bytes_used",
            "vpn_bytes_used",
            "verified_at",
            "sync_to_master_ledger",
        ]
        try:
            with self.csv_path.open("w", encoding="utf-8-sig", newline="") as cf:
                writer = csv.DictWriter(cf, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in items:
                    writer.writerow(row)
        except OSError:
            pass

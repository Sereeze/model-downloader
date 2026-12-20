-- Private state database for xiandaob/model_downloader
-- Uses WAL mode + foreign_keys=ON + busy_timeout=20000

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS download_tasks (
    task_id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    revision TEXT NOT NULL DEFAULT 'main',
    locked_commit_sha TEXT NOT NULL DEFAULT '',
    preferred_provider TEXT NOT NULL DEFAULT 'auto',
    active_provider TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'QUEUED',
    total_bytes INTEGER NOT NULL DEFAULT 0,
    downloaded_bytes INTEGER NOT NULL DEFAULT 0,
    direct_bytes_used INTEGER NOT NULL DEFAULT 0,
    vpn_bytes_used INTEGER NOT NULL DEFAULT 0,
    speed_bps REAL NOT NULL DEFAULT 0.0,
    eta_seconds INTEGER,
    local_path TEXT NOT NULL DEFAULT '',
    external_path TEXT NOT NULL DEFAULT '',
    external_volume_serial TEXT NOT NULL DEFAULT '',
    external_volume_label TEXT NOT NULL DEFAULT '',
    manifest_sha256 TEXT NOT NULL DEFAULT '',
    model_metadata_json TEXT NOT NULL DEFAULT '{}',
    pruned_files_count INTEGER NOT NULL DEFAULT 0,
    pruned_bytes_saved INTEGER NOT NULL DEFAULT 0,
    selected_files_json TEXT NOT NULL DEFAULT '[]',
    lora_base_model TEXT NOT NULL DEFAULT '',
    is_archived INTEGER NOT NULL DEFAULT 0,
    domestic_retry_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_tasks_repo ON download_tasks(repo_id);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON download_tasks(status, updated_at DESC);

CREATE TABLE IF NOT EXISTS task_files (
    file_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES download_tasks(task_id) ON DELETE CASCADE,
    rel_path TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'weight',
    expected_size INTEGER NOT NULL DEFAULT 0,
    expected_sha256 TEXT NOT NULL DEFAULT '',
    downloaded_bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'PENDING',
    source_used TEXT NOT NULL DEFAULT '',
    verified_sha256 TEXT NOT NULL DEFAULT '',
    header_check_ok INTEGER NOT NULL DEFAULT 0,
    header_summary_json TEXT NOT NULL DEFAULT '{}',
    failure_trace_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    UNIQUE(task_id, rel_path)
);

CREATE INDEX IF NOT EXISTS idx_task_files_task ON task_files(task_id, status);

CREATE TABLE IF NOT EXISTS file_chunks (
    file_id INTEGER NOT NULL REFERENCES task_files(file_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_byte INTEGER NOT NULL,
    end_byte INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    source_channel TEXT NOT NULL DEFAULT '',
    provider_name TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    PRIMARY KEY (file_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS vpn_approvals (
    approval_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES download_tasks(task_id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'PENDING',
    missing_files_json TEXT NOT NULL DEFAULT '[]',
    requested_vpn_bytes INTEGER NOT NULL DEFAULT 0,
    approved_max_bytes INTEGER NOT NULL DEFAULT 0,
    consumed_vpn_bytes INTEGER NOT NULL DEFAULT 0,
    domestic_failure_reasons_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    decided_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_vpn_approvals_status ON vpn_approvals(status, task_id);

CREATE TABLE IF NOT EXISTS traffic_ledger (
    date_ymd TEXT NOT NULL,
    channel TEXT NOT NULL,      -- 'DIRECT' | 'VPN'
    provider TEXT NOT NULL,     -- 'modelscope' | 'hf-mirror' | 'gitee-ai' | 'modelers' | 'hf-official'
    bytes_transferred INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (date_ymd, channel, provider)
);

CREATE TABLE IF NOT EXISTS task_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES download_tasks(task_id) ON DELETE CASCADE,
    level TEXT NOT NULL DEFAULT 'INFO',
    source TEXT NOT NULL DEFAULT 'engine',
    message TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_task_events_task ON task_events(task_id, event_id DESC);

CREATE TABLE IF NOT EXISTS offload_jobs (
    job_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES download_tasks(task_id) ON DELETE CASCADE,
    mode TEXT NOT NULL,         -- 'COPY' | 'MOVE'
    target_drive_root TEXT NOT NULL,
    target_dir TEXT NOT NULL,
    volume_label TEXT NOT NULL DEFAULT '',
    volume_serial TEXT NOT NULL DEFAULT '',
    total_bytes INTEGER NOT NULL DEFAULT 0,
    copied_bytes INTEGER NOT NULL DEFAULT 0,
    verified_files INTEGER NOT NULL DEFAULT 0,
    total_files INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'RUNNING',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    completed_at TEXT
);

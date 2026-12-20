/* Zero-Node.js Native Frontend Controller for xiandaob/model_downloader */
(function () {
  "use strict";

  const IS_FILE_PROTO = location.protocol === "file:" || !location.host;
  const API_ORIGIN = IS_FILE_PROTO ? "http://127.0.0.1:18770" : "";
  const WS_ORIGIN = IS_FILE_PROTO
    ? "ws://127.0.0.1:18770"
    : `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}`;

  const state = {
    tasks: [],
    traffic: {},
    disk: {},
    drives: [],
    pendingVpnApprovals: [],
    offloadJobs: [],
    settings: {},
    network: {},
    speedHistory: [], // { directMBs, vpnMBs }
    inspectedPlan: null,
    queueView: "active", // 'active' | 'archived'
    pendingDupPayload: null,
    batchChecklist: null,
  };

  // ── Formatting Utilities ───────────────────────────────────────────────────
  function fmtBytes(bytes) {
    const b = Number(bytes || 0);
    if (b <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB", "TB"];
    const i = Math.min(units.length - 1, Math.floor(Math.log(b) / Math.log(1024)));
    const val = b / Math.pow(1024, i);
    return `${val.toFixed(i >= 2 ? 2 : 0)} ${units[i]}`;
  }

  function fmtSpeed(bps) {
    const b = Number(bps || 0);
    if (b < 1024) return "0.0 MB/s";
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB/s`;
    return `${(b / (1024 * 1024)).toFixed(2)} MB/s`;
  }

  function fmtEta(sec) {
    if (sec === null || sec === undefined || sec < 0) return "--";
    if (sec === 0) return "已完成";
    const s = Math.round(sec);
    if (s < 60) return `${s} 秒`;
    if (s < 3600) return `${Math.floor(s / 60)} 分 ${s % 60} 秒`;
    return `${Math.floor(s / 3600)} 小时 ${Math.floor((s % 3600) / 60)} 分`;
  }

  function esc(str) {
    return String(str === null || str === undefined ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function toast(msg) {
    const stack = document.getElementById("toastStack");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function api(path, opts = {}) {
    const url = path.startsWith("http") ? path : `${API_ORIGIN}${path}`;
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `请求失败 (${res.status})`);
    }
    return data;
  }

  // ── Provider & Model Hub External URL Builders ─────────────────────────────
  function buildProviderWebUrl(provider, repoId, providerRepoMap = {}) {
    const cleanCanon = String(repoId || "").trim().replace(/^\/+|\/+$/g, "");
    const mapped = providerRepoMap && providerRepoMap[provider];
    const targetRepo = String(mapped || cleanCanon).trim().replace(/^\/+|\/+$/g, "");
    if (!targetRepo || !targetRepo.includes("/")) return "";
    switch (provider) {
      case "modelscope":
        return `https://modelscope.cn/models/${targetRepo}`;
      case "hf-mirror":
      case "direct-id":
        return `https://hf-mirror.com/${targetRepo}`;
      case "gitee-ai":
        return `https://ai.gitee.com/${targetRepo}`;
      case "modelers":
        return `https://modelers.cn/models/${targetRepo}`;
      case "huggingface":
        return cleanCanon.includes("/") ? `https://huggingface.co/${cleanCanon}` : "";
      default:
        return "";
    }
  }

  function buildPrimaryRepoUrl(repoId, sources = [], providerRepoMap = {}) {
    for (const s of sources || []) {
      const u = buildProviderWebUrl(s, repoId, providerRepoMap);
      if (u) return u;
    }
    return buildProviderWebUrl("hf-mirror", repoId, providerRepoMap);
  }

  function renderSourceLinkBadges(sources = [], repoId = "", providerRepoMap = {}, includeHfOrigin = true) {
    const cleanCanon = String(repoId || "").trim().replace(/^\/+|\/+$/g, "");
    const parts = (sources || []).map((s) => {
      const url = buildProviderWebUrl(s, cleanCanon, providerRepoMap);
      if (url) {
        const mappedRepo = (providerRepoMap && providerRepoMap[s]) || cleanCanon;
        const label = s === "direct-id" ? "hf-mirror" : s;
        return `<a class="badge badge-direct badge-link" href="${esc(url)}" target="_blank" rel="noopener noreferrer" title="点击跳转至 ${esc(label)} 模型主页 (${esc(mappedRepo)})">${esc(label)} ↗</a>`;
      }
      return `<span class="badge badge-blue">${esc(s)}</span>`;
    });
    if (includeHfOrigin && cleanCanon.includes("/")) {
      const hfUrl = `https://huggingface.co/${cleanCanon}`;
      parts.push(
        `<a class="badge badge-muted badge-link" href="${esc(hfUrl)}" target="_blank" rel="noopener noreferrer" title="点击跳转至 Hugging Face 官方原站 (${esc(cleanCanon)})">HF原站 ↗</a>`
      );
    }
    return parts.join(" ");
  }

  const DOMESTIC_SOURCE_CHOICES = [
    { value: "auto", label: "自动择优(四源)" },
    { value: "modelscope", label: "ModelScope 魔搭" },
    { value: "hf-mirror", label: "HF-Mirror 镜像" },
    { value: "gitee-ai", label: "Gitee AI 模力方舟" },
    { value: "modelers", label: "魔乐社区 Modelers" },
  ];

  function buildProviderSelectOptions(selectedVal = "auto", availableSources = null) {
    const availSet = Array.isArray(availableSources) ? new Set(availableSources) : null;
    const cur = (selectedVal || "auto").toLowerCase();
    return DOMESTIC_SOURCE_CHOICES.map((opt) => {
      const isAvail = availSet && opt.value !== "auto" && availSet.has(opt.value);
      const mark = availSet && opt.value !== "auto" ? (isAvail ? " ✓已收录" : "") : "";
      return `<option value="${esc(opt.value)}" ${opt.value === cur ? "selected" : ""}>${esc(opt.label)}${mark}</option>`;
    }).join("");
  }

  // ── Status Labels ──────────────────────────────────────────────────────────
  function statusBadgeHtml(status, activeProvider, retryCount = 0) {
    const provText = activeProvider ? ` · ${esc(activeProvider)}` : "";
    switch (status) {
      case "QUEUED":
        return `<span class="badge badge-muted">排队中</span>`;
      case "RESOLVING":
        return `<span class="badge badge-blue">解析锁定清单 (零VPN)</span>`;
      case "DOWNLOADING_DIRECT":
        return `<span class="badge badge-direct">🟢 国内直连下载中${provText}</span>`;
      case "RETRYING_DOMESTIC":
        return `<span class="badge badge-blue">🔄 国内源冷却自动重连中 (第 ${retryCount || 1} 轮·免手动干预)</span>`;
      case "WAITING_VPN_APPROVAL":
        return `<span class="badge badge-vpn">🛑 硬门控挂起：待您审批 VPN</span>`;
      case "DOWNLOADING_VPN":
        return `<span class="badge badge-vpn">🟠 已授权 VPN 补齐差额${provText}</span>`;
      case "VERIFYING":
        return `<span class="badge badge-blue">🔍 三层完整性校验中</span>`;
      case "COMPLETED_LOCAL":
        return `<span class="badge badge-direct">✅ 已校验落盘 (本地暂存仓)</span>`;
      case "ARCHIVED_EXTERNAL":
        return `<span class="badge badge-blue">💾 已归档外接盘 (本地已释放)</span>`;
      case "PAUSED":
        return `<span class="badge badge-muted">⏸️ 已暂停 (保留断点)</span>`;
      case "FAILED":
        return `<span class="badge badge-err">❌ 异常中断 (可续传)</span>`;
      case "CANCELLED":
        return `<span class="badge badge-muted">已取消</span>`;
      default:
        return `<span class="badge badge-muted">${esc(status)}</span>`;
    }
  }

  // ── Top Telemetry & Speed Chart Rendering ──────────────────────────────────
  function renderTelemetry() {
    // 1. Physical NIC & Egress Guard
    const nic = (state.network && state.network.active_physical_nic) || {};
    const egress = (state.network && state.network.egress_status) || null;
    const nicTitle = document.getElementById("nicMainTitle");
    const nicSub = document.getElementById("nicSubDesc");
    const egressBanner = document.getElementById("egressBanner");

    if (nic && nic.friendly_name) {
      nicTitle.textContent = `已绑定物理网卡：${nic.friendly_name} (#${nic.if_index})`;
      nicSub.textContent = `${nic.description} · IP ${nic.ipv4_address} · 网关 ${nic.gateway_ipv4 || "直连"}`;
    } else {
      nicTitle.textContent = "未识别到可用物理网卡";
      nicSub.textContent = (nic && nic.error) || "直连防偷跑保护已暂停外部连接";
    }

    if (egress) {
      egressBanner.textContent = egress.message || "";
      egressBanner.className = "egress-banner " + (egress.ok ? "ok" : "err");
    }

    // 2. Dual-Track Traffic Meter
    const tf = state.traffic || {};
    document.getElementById("directTotalVal").textContent = fmtBytes(tf.total_direct_bytes || 0);
    document.getElementById("directRateVal").textContent =
      `实时 ${fmtSpeed(tf.direct_speed_bps)} · 今日 ${fmtBytes(tf.today_direct_bytes || 0)}`;
    document.getElementById("vpnTotalVal").textContent = fmtBytes(tf.total_vpn_bytes || 0);
    document.getElementById("vpnRateVal").textContent =
      `实时 ${fmtSpeed(tf.vpn_speed_bps)} · 今日 ${fmtBytes(tf.today_vpn_bytes || 0)} / 上限 ${fmtBytes(tf.vpn_daily_limit_bytes || 0)}`;
    document.getElementById("vpnSavedBadge").textContent =
      `累计省流 ${fmtBytes(tf.vpn_saved_bytes || 0)} (${tf.direct_ratio_percent ?? 100}%)`;

    const limitBytes = Number(tf.vpn_daily_limit_bytes || 1);
    const usedTodayVpn = Number(tf.today_vpn_bytes || 0);
    const vpnPct = limitBytes > 0 ? Math.min(100, (usedTodayVpn / limitBytes) * 100) : 0;
    document.getElementById("vpnLimitBar").style.width = `${vpnPct.toFixed(1)}%`;

    // 3. Staging Disk Status
    const dk = state.disk || {};
    document.getElementById("stagingPathTitle").textContent = dk.staging_dir || "D:\\新建文件夹";
    document.getElementById("stagingSpaceDesc").textContent =
      `剩余可用 ${fmtBytes(dk.drive_free_bytes)} · 暂存已占 ${fmtBytes(dk.vault_models_bytes)} · 保留水位 ${dk.reserve_gb || 20} GB`;
    const diskTotal = Number(dk.drive_total_bytes || 1);
    const diskUsed = Number(dk.drive_used_bytes || 0);
    document.getElementById("diskUsageBar").style.width =
      `${Math.min(100, (diskUsed / diskTotal) * 100).toFixed(1)}%`;

    // 4. Urgent VPN Gate Banner
    const approvals = state.pendingVpnApprovals || [];
    const strip = document.getElementById("vpnAlertStrip");
    if (approvals.length > 0) {
      strip.classList.remove("hidden");
      const first = approvals[0];
      document.getElementById("vpnAlertTitle").textContent =
        `🛑 ${approvals.length} 个下载任务触发 VPN 硬门控挂起（例如：${first.repo_id}）`;
      document.getElementById("vpnAlertDesc").textContent =
        first.requested_vpn_bytes > 0
          ? `国内四源已完成其余部分，仅剩 ${fmtBytes(first.requested_vpn_bytes)} 差额分块需您确认是否允许走 VPN。`
          : `国内四源均未收录该仓库清单，需您确认是否允许经 VPN 向官方 Hugging Face 查询清单。`;
    } else {
      strip.classList.add("hidden");
    }

    // 5. Record speed sample & redraw canvas
    state.speedHistory.push({
      directMBs: Number(tf.direct_speed_bps || 0) / (1024 * 1024),
      vpnMBs: Number(tf.vpn_speed_bps || 0) / (1024 * 1024),
    });
    if (state.speedHistory.length > 120) state.speedHistory.shift();
    drawSpeedCanvas();

    // 6. Render tasks & vault lists
    renderTasksList();
    renderVaultList();
    renderOffloadJobs();
  }

  function drawSpeedCanvas() {
    const canvas = document.getElementById("speedCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const hist = state.speedHistory;
    if (hist.length < 2) return;

    let maxVal = 5.0;
    for (const pt of hist) {
      maxVal = Math.max(maxVal, pt.directMBs * 1.15, pt.vpnMBs * 1.15);
    }

    // Subtle grid lines
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const y = (h / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    function plotLine(key, stroke, fill) {
      ctx.beginPath();
      hist.forEach((pt, idx) => {
        const x = (idx / 119) * w;
        const y = h - 6 - (pt[key] / maxVal) * (h - 16);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.stroke();

      const lastX = ((hist.length - 1) / 119) * w;
      ctx.lineTo(lastX, h);
      ctx.lineTo(0, h);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    }

    plotLine("directMBs", "#10b981", "rgba(16, 185, 129, 0.16)");
    plotLine("vpnMBs", "#f59e0b", "rgba(245, 158, 11, 0.2)");

    ctx.fillStyle = "rgba(230,237,247,0.65)";
    ctx.font = "11px Consolas, monospace";
    ctx.fillText(`峰值刻度: ${maxVal.toFixed(1)} MB/s`, 10, 15);
  }

  // ── Tasks List Rendering (with Active vs Archived Sub-Views) ─────────────
  function renderTasksList() {
    const container = document.getElementById("tasksContainer");
    const runningCount = state.tasks.filter((t) =>
      ["QUEUED", "RESOLVING", "DOWNLOADING_DIRECT", "RETRYING_DOMESTIC", "WAITING_VPN_APPROVAL", "DOWNLOADING_VPN", "VERIFYING"].includes(t.status)
    ).length;
    document.getElementById("activeTaskCount").textContent = String(runningCount);

    const activeTasks = state.tasks.filter((t) => !Number(t.is_archived || 0));
    const archivedTasks = state.tasks.filter((t) => Number(t.is_archived || 0) === 1);
    document.getElementById("qCountActive").textContent = String(activeTasks.length);
    document.getElementById("qCountArchived").textContent = String(archivedTasks.length);

    // Prevent 450ms WebSocket redraw from closing an actively open <select> menu inside task cards
    if (container.contains(document.activeElement) && document.activeElement.tagName === "SELECT") {
      return;
    }

    const listToShow = state.queueView === "archived" ? archivedTasks : activeTasks;

    if (!listToShow.length) {
      container.innerHTML =
        state.queueView === "archived"
          ? `<div class="empty-state">暂无已归档历史任务。下载完成后可点击「一键收纳归档已完成记录」将旧任务整理至此处。</div>`
          : `<div class="empty-state">当前活跃队列为空，可在上方输入仓库名或前往「模糊搜索与智能选型」搜索开源模型（支持多任务同时并行下载）。</div>`;
      return;
    }

    container.innerHTML = listToShow
      .map((t) => {
        const isWaitingVpn = t.status === "WAITING_VPN_APPROVAL";
        const isRunning = ["RESOLVING", "DOWNLOADING_DIRECT", "RETRYING_DOMESTIC", "DOWNLOADING_VPN", "QUEUED"].includes(t.status);
        const canResume = ["PAUSED", "FAILED"].includes(t.status);
        const isFinished = ["COMPLETED_LOCAL", "ARCHIVED_EXTERNAL", "CANCELLED"].includes(t.status);
        const isArchived = Number(t.is_archived || 0) === 1;
        const pct = Number(t.progress_percent || 0).toFixed(1);
        const barCls = t.status === "DOWNLOADING_VPN" || isWaitingVpn ? "amber" : "";

        return `
          <div class="task-card ${isWaitingVpn ? "waiting-vpn" : ""}">
            <div class="task-top">
              <div class="task-title-group">
                <a class="task-repo repo-link" href="${esc(buildProviderWebUrl(t.active_provider || "hf-mirror", t.repo_id) || buildPrimaryRepoUrl(t.repo_id))}" target="_blank" rel="noopener noreferrer" title="点击在新标签页打开模型主页">${esc(t.repo_id)} ↗</a>
                ${statusBadgeHtml(t.status, t.active_provider, t.domestic_retry_count)}
                ${t.locked_commit_sha ? `<code>commit: ${esc(t.locked_commit_sha.slice(0, 10))}</code>` : ""}
                ${t.pruned_bytes_saved > 0 ? `<span class="badge badge-direct">去重省流 ${fmtBytes(t.pruned_bytes_saved)}</span>` : ""}
              </div>
              <div class="task-actions">
                ${
                  !isFinished
                    ? `<select class="compact-prov-select" title="随时切换从哪个国内源下载" onchange="window.mdSwitchTaskProvider('${esc(t.task_id)}', this.value)">
                         ${buildProviderSelectOptions(t.preferred_provider || "auto")}
                       </select>`
                    : ""
                }
                ${isWaitingVpn ? `<button class="btn btn-xs btn-amber" onclick="window.mdOpenVpnGate('${esc(t.task_id)}')">审批 VPN 请求</button>` : ""}
                ${isRunning ? `<button class="btn btn-xs btn-ghost" onclick="window.mdTaskAction('${esc(t.task_id)}','pause')">暂停</button>` : ""}
                ${canResume ? `<button class="btn btn-xs btn-primary" onclick="window.mdTaskAction('${esc(t.task_id)}','resume')">断点续传</button>` : ""}
                ${!isFinished ? `<button class="btn btn-xs btn-danger" onclick="window.mdTaskAction('${esc(t.task_id)}','cancel')">取消</button>` : ""}
                ${isFinished && !isArchived ? `<button class="btn btn-xs btn-ghost" onclick="window.mdTaskAction('${esc(t.task_id)}','archive')">收纳归档</button>` : ""}
                ${isArchived ? `<button class="btn btn-xs btn-ghost" onclick="window.mdTaskAction('${esc(t.task_id)}','unarchive')">移回主列表</button>` : ""}
                <button class="btn btn-xs btn-ghost" onclick="window.mdShowTaskDetail('${esc(t.task_id)}')">分片与日志明细</button>
              </div>
            </div>
            <div class="progress-track">
              <div class="progress-fill ${barCls}" style="width: ${pct}%"></div>
            </div>
            <div class="task-metrics">
              <span>进度：<strong>${pct}%</strong> (${fmtBytes(t.downloaded_bytes)} / ${fmtBytes(t.total_bytes)})</span>
              <span>实时网速：<strong>${fmtSpeed(t.speed_bps)}</strong></span>
              <span>预计剩余：<strong>${fmtEta(t.eta_seconds)}</strong></span>
              <span>国内直连已下：<strong style="color:#34d399">${fmtBytes(t.direct_bytes_used)}</strong></span>
              <span>VPN 消耗：<strong style="color:#fbbf24">${fmtBytes(t.vpn_bytes_used)}</strong></span>
              ${t.local_path ? `<span>落盘路径：<code>${esc(t.local_path)}</code></span>` : ""}
            </div>
            ${t.error_message ? `<div class="task-error">${esc(t.error_message)}</div>` : ""}
          </div>
        `;
      })
      .join("");
  }

  // ── Vault & External Drive Offload Rendering ───────────────────────────────
  function renderVaultList() {
    const completed = state.tasks.filter((t) =>
      ["COMPLETED_LOCAL", "ARCHIVED_EXTERNAL"].includes(t.status)
    );
    document.getElementById("vaultModelCount").textContent = String(completed.length);
    const box = document.getElementById("vaultModelsList");

    if (!completed.length) {
      box.innerHTML = `<div class="empty-state">暂无已完成三层校验的模型。下载并校验通过后的模型将自动出现在此处，供一键转存外接移动硬盘。</div>`;
      return;
    }

    box.innerHTML = completed
      .map((t) => {
        const meta = t.model_metadata || {};
        const structTags = [];
        if (meta.model_type) structTags.push(`架构: ${meta.model_type}`);
        if (meta.num_hidden_layers) structTags.push(`${meta.num_hidden_layers} 层 / 维度 ${meta.hidden_size || "?"}`);
        if (meta.measured_params_b) structTags.push(`实测参数: ${meta.measured_params_b}B`);
        if (meta.tensor_dtypes && meta.tensor_dtypes.length) structTags.push(`精度: ${meta.tensor_dtypes.join(",")}`);
        if (meta.weight_kind === "adapter") structTags.push(`LoRA 底座: ${meta.base_model_name_or_path || "待核"}`);

        const canOffload = t.status === "COMPLETED_LOCAL";
        return `
          <div class="task-card">
            <div class="task-top">
              <div class="task-title-group">
                <span class="task-repo">${esc(t.repo_id)}</span>
                ${statusBadgeHtml(t.status, "")}
                <code>SHA-256 根指纹: ${esc((t.manifest_sha256 || "").slice(0, 16))}...</code>
                <span class="badge badge-muted">${fmtBytes(t.total_bytes)}</span>
              </div>
              <div class="task-actions">
                ${canOffload ? `<button class="btn btn-xs btn-success" onclick="window.mdStartOffload('${esc(t.task_id)}')">转存至所选外接盘</button>` : ""}
                <button class="btn btn-xs btn-ghost" onclick="window.mdShowTaskDetail('${esc(t.task_id)}')">校验凭据详情</button>
              </div>
            </div>
            <div class="task-metrics">
              ${structTags.map((s) => `<span>${esc(s)}</span>`).join("")}
            </div>
            <div class="task-metrics">
              ${t.local_path && t.status === "COMPLETED_LOCAL" ? `<span>本地路径：<code>${esc(t.local_path)}</code></span>` : ""}
              ${t.external_path ? `<span>外接盘路径 [${esc(t.external_volume_label || "外接卷")} #${esc(t.external_volume_serial)}]：<code>${esc(t.external_path)}</code></span>` : ""}
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderDrivesDropdown(drives) {
    state.drives = drives || [];
    const pill = document.getElementById("extDrivePill");
    const extOnly = state.drives.filter((d) => !d.is_staging_drive);
    if (extOnly.length > 0) {
      const d0 = extOnly[0];
      pill.className = "drive-pill";
      pill.textContent = `外接盘在线 ${d0.drive_root} (${fmtBytes(d0.free_bytes)} 可用)`;
    } else {
      pill.className = "drive-pill warn";
      pill.textContent = "未检测到独立外接盘";
    }

    const sel = document.getElementById("targetDriveSelect");
    const dirInput = document.getElementById("targetOffloadDir");
    if (!state.drives.length) {
      sel.innerHTML = `<option value="">未检测到可用目标磁盘</option>`;
      return;
    }
    sel.innerHTML = state.drives
      .map(
        (d) =>
          `<option value="${esc(d.drive_root)}">${esc(d.drive_root)} [${esc(d.volume_label)}] 序列号#${esc(d.volume_serial)} · 剩余 ${fmtBytes(d.free_bytes)} (${d.is_staging_drive ? "当前暂存同盘" : "推荐外接/扩展卷"})</option>`
      )
      .join("");

    const preferred = extOnly[0] || state.drives[0];
    if (preferred && !dirInput.value) {
      sel.value = preferred.drive_root;
      dirInput.value = `${preferred.drive_root}OpenSourceModels`;
    }
    sel.onchange = () => {
      if (sel.value) dirInput.value = `${sel.value}OpenSourceModels`;
    };
  }

  function renderOffloadJobs() {
    const box = document.getElementById("offloadJobsList");
    const jobs = state.offloadJobs || [];
    if (!jobs.length) {
      box.innerHTML = "";
      return;
    }
    box.innerHTML = jobs
      .slice(0, 5)
      .map((j) => {
        const pct = j.total_bytes > 0 ? Math.min(100, (j.copied_bytes / j.total_bytes) * 100).toFixed(1) : "0.0";
        return `
          <div class="cand-card">
            <div style="flex:1">
              <div>
                <strong>[${esc(j.mode === "MOVE" ? "迁移释放本地空间" : "备份拷贝")}]</strong>
                目标：<code>${esc(j.target_dir)}</code> (卷序列号 #${esc(j.volume_serial)})
                · 状态：<strong>${esc(j.status)}</strong> (${j.verified_files}/${j.total_files} 文件已二次 SHA-256 核验)
              </div>
              <div class="progress-track thin" style="margin-top:6px">
                <div class="progress-fill blue" style="width:${pct}%"></div>
              </div>
              ${j.error_message ? `<div class="task-error">${esc(j.error_message)}</div>` : ""}
            </div>
            <span><strong>${pct}%</strong></span>
          </div>
        `;
      })
      .join("");
  }

  // ── Deterministic Fuzzy Search & File Inspector ────────────────────────────
  async function doFuzzySearch() {
    const q = document.getElementById("fuzzySearchInput").value.trim();
    if (!q) {
      toast("请输入想要搜索的模型名称");
      return;
    }
    const listBox = document.getElementById("searchResultsList");
    const statsBox = document.getElementById("searchSourceStats");
    listBox.innerHTML = `<div class="empty-state">正在通过物理网卡直连并发检索国内四源（ModelScope / HF-Mirror / Gitee AI / 魔乐社区）...</div>`;
    try {
      const data = await api(`/api/v1/search?q=${encodeURIComponent(q)}&limit=20`);
      const stats = data.source_stats || {};
      statsBox.innerHTML = Object.entries(stats)
        .map(([prov, info]) => {
          const ok = info.status === "ok";
          return `<span class="badge ${ok ? "badge-direct" : "badge-muted"}">${esc(prov)}: ${info.count} 条${ok ? "" : " (未响应)"}</span>`;
        })
        .join("");

      const cands = data.candidates || [];
      if (!cands.length) {
        listBox.innerHTML = `<div class="empty-state">国内源未检索到与 "${esc(q)}" 匹配的开源模型，请尝试英文原名或直接输入 Org/Repo。</div>`;
        return;
      }

      listBox.innerHTML = cands
        .map((c, idx) => {
          const provMap = c.provider_repo_map || {};
          const availList = c.available_sources || [];
          const primaryUrl = buildPrimaryRepoUrl(c.repo_id, availList, provMap);
          const srcBadges = renderSourceLinkBadges(availList, c.repo_id, provMap, true);
          const gatedBadge = c.gated ? `<span class="badge badge-vpn">Gated 需 HF_TOKEN</span>` : "";
          // Smart default on search card: if HF is gated and no HF_TOKEN configured, preselect modelscope when available!
          const defaultCardProv =
            c.gated && !(state.settings && state.settings.hf_token_configured) && availList.includes("modelscope")
              ? "modelscope"
              : "auto";
          let localBadge = "";
          if (c.local_status === "COMPLETED_LOCAL") {
            localBadge = `<span class="badge badge-blue">✅ 已在本地暂存仓</span>`;
          } else if ((c.local_status || "").startsWith("ARCHIVED_EXTERNAL")) {
            localBadge = `<span class="badge badge-blue">💾 已在${esc(c.local_status.split(":")[1] || "外接盘")}</span>`;
          }
          return `
            <div class="cand-card">
              <div>
                <div class="cand-title">
                  <a class="repo-link" href="${esc(primaryUrl)}" target="_blank" rel="noopener noreferrer" title="点击打开国内源模型主页">${esc(c.repo_id)} ↗</a>
                  <span class="muted">(匹配度 ${c.match_score} · 下载 ${Number(c.downloads || 0).toLocaleString()})</span>
                </div>
                <div class="cand-tags">
                  ${srcBadges}
                  ${gatedBadge}
                  ${localBadge}
                  ${c.pipeline_tag ? `<span class="badge badge-muted">${esc(c.pipeline_tag)}</span>` : ""}
                </div>
              </div>
              <div class="task-actions" style="align-items:center">
                <select id="candProv-${idx}" class="compact-prov-select" title="选择从哪个源下载">
                  ${buildProviderSelectOptions(defaultCardProv, availList)}
                </select>
                <button class="btn btn-xs btn-ghost" onclick="window.mdInspectFromCard('${esc(c.repo_id)}', ${idx})">预览清单</button>
                <button class="btn btn-xs btn-success" onclick="window.mdCreateFromCard('${esc(c.repo_id)}', ${idx})">一键全量下载</button>
              </div>
            </div>
          `;
        })
        .join("");
    } catch (err) {
      listBox.innerHTML = `<div class="task-error">检索异常：${esc(err.message)}</div>`;
    }
  }

  window.mdInspectFromCard = function (repoId, idx) {
    const sel = document.getElementById(`candProv-${idx}`);
    const pref = sel ? sel.value : "auto";
    window.mdInspectRepo(repoId, "main", "", pref);
  };

  window.mdCreateFromCard = function (repoId, idx) {
    const sel = document.getElementById(`candProv-${idx}`);
    const pref = sel ? sel.value : "auto";
    window.mdQuickCreateTask(repoId, "main", pref);
  };

  window.mdInspectRepo = async function (repoId, revision = "main", policy = "", preferredProvider = "auto") {
    // Switch to search tab if called from quick bar
    activateTab("tab-search");
    const panel = document.getElementById("repoInspectorPanel");
    panel.innerHTML = `<div class="empty-state">正在免代理拉取 <code>${esc(repoId)}</code> 的版本锁、本地/总账查重状态与全量文件清单...</div>`;
    try {
      const qsPolicy = policy ? `&policy=${encodeURIComponent(policy)}` : "";
      const qsPref = preferredProvider ? `&preferred_provider=${encodeURIComponent(preferredProvider)}` : "";
      const data = await api(`/api/v1/repos/inspect?repo_id=${encodeURIComponent(repoId)}&revision=${encodeURIComponent(revision)}${qsPolicy}${qsPref}`);
      if (!data.found_in_domestic) {
        panel.innerHTML = `
          <div>
            <h3>${esc(repoId)}</h3>
            <div class="task-error" style="margin:10px 0">${esc(data.message)}</div>
            <button class="btn btn-amber" onclick="window.mdQuickCreateTask('${esc(repoId)}','${esc(revision)}','${esc(preferredProvider)}')">仍加入队列（将先多轮重试国内源后再询问您）</button>
          </div>
        `;
        return;
      }

      const plan = data.selection_plan;
      const dup = data.duplicate_check || { exists: false, matches: [] };
      // Preserve logical branch (e.g. 'main') so non-HF domestic mirrors (ModelScope/GiteeAI/Modelers) can also match files!
      state.inspectedPlan = {
        repoId,
        revision: revision || "main",
        policy: plan.policy,
        preferredProvider: preferredProvider || "auto",
        files: plan.files,
      };

      const dupAlert = dup.exists
        ? `<div class="task-error" style="background:var(--amber-soft);color:#fde68a;border:1px solid var(--amber);margin:8px 0">
             <strong>⚠️ 查重提醒：该模型已有记录！</strong>
             <ul style="padding-left:18px;margin-top:4px">
               ${dup.matches.map((m) => `<li><strong>[${esc(m.source)}]</strong> ${esc(m.detail)} (<code>${esc(m.location)}</code>)</li>`).join("")}
             </ul>
           </div>`
        : "";

      const loraAlert = plan.is_lora_adapter
        ? `<div class="egress-banner" style="background:var(--amber-soft);color:#fde68a;margin:8px 0">
             检测到 LoRA 适配器！依赖底座：<code>${esc(plan.lora_base_model || "未声明")}</code>
             (${data.lora_base_status === "NOT_DOWNLOADED" ? "本地尚未下载该底座" : "本地已就绪"})
             ${plan.lora_base_model && data.lora_base_status === "NOT_DOWNLOADED" ? `<button class="btn btn-xs btn-amber" style="margin-left:8px" onclick="window.mdQuickCreateTask('${esc(plan.lora_base_model)}')">顺带入队下载底座</button>` : ""}
           </div>`
        : "";

      const isAllPolicy = plan.policy !== "dedup_weights";
      const policyToggleBtn = plan.dedup_candidate_bytes > 0
        ? (isAllPolicy
            ? `<button class="btn btn-xs btn-ghost" style="margin-left:8px" onclick="window.mdInspectRepo('${esc(repoId)}','${esc(revision)}','dedup_weights','${esc(preferredProvider)}')">检测到双份旧格式权重，点此一键跳过节省 ${fmtBytes(plan.dedup_candidate_bytes)}</button>`
            : `<button class="btn btn-xs btn-ghost" style="margin-left:8px" onclick="window.mdInspectRepo('${esc(repoId)}','${esc(revision)}','all','${esc(preferredProvider)}')">切换回 100% 全量完整下载</button>`)
        : "";

      const inspectProvMap = data.provider_repo_map || {};
      const availDomSources = data.available_domestic_sources || [];
      const inspectSrcLinks = renderSourceLinkBadges(
        availDomSources,
        repoId,
        inspectProvMap,
        true
      );
      const inspectPrimaryUrl = buildPrimaryRepoUrl(repoId, [data.anchor_provider, ...availDomSources], inspectProvMap);
      const anchorRepoNote =
        data.anchor_provider_repo_id && data.anchor_provider_repo_id !== repoId
          ? ` (${esc(data.anchor_provider_repo_id)})`
          : "";
      const autoBypassBanner =
        data.anchor_reason === "auto_bypass_gated"
          ? `<div class="egress-banner ok" style="margin-top:8px">
               🔓 检测到 HF 原仓为 Gated 受限模型且本地未填 HF_TOKEN，已自动将版本锚点切至免鉴权国内源 <strong>${esc(data.anchor_provider)}${anchorRepoNote}</strong>，可直接一键下载！
             </div>`
          : "";

      panel.innerHTML = `
        <div>
          <h3><a class="repo-link" href="${esc(inspectPrimaryUrl)}" target="_blank" rel="noopener noreferrer" title="点击打开模型主页">${esc(repoId)} ↗</a></h3>
          <p class="muted" style="margin-top:4px">
            当前清单锚点源: <strong>${esc(data.anchor_provider)}${anchorRepoNote}</strong> ·
            锁定 Commit: <code>${esc((data.commit_sha || "").slice(0, 12))}</code>
            ${data.license ? ` · 许可证: <code>${esc(data.license)}</code>` : ""}
          </p>
          <div class="cand-tags" style="margin-top:6px">
            <span class="muted" style="align-self:center">直达模型源：</span>
            ${inspectSrcLinks}
          </div>
          ${autoBypassBanner}
          ${data.gated ? `<div class="task-error">该锚点源为 Gated 受限模型，请确保已在「系统设置」填入 HF_TOKEN，或在下方下拉框切换至免鉴权的 ModelScope 魔搭等国内源。</div>` : ""}
          ${dupAlert}
          ${loraAlert}
          <div class="egress-banner ok" style="margin:10px 0">
            ${isAllPolicy
              ? `<strong>全量模式（免核查）</strong>：已全选仓库全部 <strong>${plan.selected_count}</strong> 个文件（总计 <strong>${fmtBytes(plan.selected_bytes)}</strong>，零遗漏）`
              : `<strong>双份旧权重去重模式</strong>：已选 <strong>${plan.selected_count}</strong> 个文件（<strong>${fmtBytes(plan.selected_bytes)}</strong>），跳过双份旧权重省流 <strong>${fmtBytes(plan.pruned_bytes_saved)}</strong>`}
            ${policyToggleBtn}
          </div>
          <div style="display:flex;gap:8px;margin-bottom:10px;align-items:center">
            <select id="inspectPrefProvider" style="width:auto" title="切换下载源（自动同步切换对应源的文件清单）">
              ${buildProviderSelectOptions(preferredProvider || "auto", availDomSources)}
            </select>
            <button class="btn btn-success" style="flex:1" onclick="window.mdEnqueueInspected()">开始下载所选文件</button>
          </div>
          <div class="file-check-list">
            ${plan.files
              .map(
                (f, idx) => `
              <div class="file-row ${f.selected ? "" : "pruned"}">
                <label>
                  <input type="checkbox" class="inspect-file-cb" data-idx="${idx}" ${f.selected ? "checked" : ""} />
                  <span>${esc(f.rel_path)}</span>
                </label>
                <span class="muted">${fmtBytes(f.size)}${f.prune_reason ? ` · ${esc(f.prune_reason)}` : ""}</span>
              </div>
            `
              )
              .join("")}
          </div>
        </div>
      `;
      const provSelEl = document.getElementById("inspectPrefProvider");
      if (provSelEl) {
        provSelEl.addEventListener("change", () => {
          window.mdInspectRepo(repoId, revision, plan.policy, provSelEl.value);
        });
      }
    } catch (err) {
      panel.innerHTML = `<div class="task-error">解析文件清单失败：${esc(err.message)}</div>`;
    }
  };

  async function submitCreateTask(payload) {
    try {
      const res = await api("/api/v1/tasks", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (res.duplicate_found) {
        state.pendingDupPayload = { ...payload, force_duplicate: true };
        const body = document.getElementById("dupModalBody");
        body.innerHTML = `
          <div>
            <p>入队前联合查重发现 <strong>${esc(payload.repo_id)}</strong> 已存在以下记录：</p>
            <ul style="padding-left:18px;margin:10px 0;font-size:13px">
              ${(res.matches || [])
                .map(
                  (m) => `<li style="margin-bottom:6px">
                    <span class="badge badge-amber" style="background:var(--amber-soft);color:#fbbf24">${esc(m.source)}</span>
                    ${esc(m.detail)}<br/>
                    <span class="muted">位置：<code>${esc(m.location)}</code>${m.commit_sha ? ` · Commit: <code>${esc(m.commit_sha)}</code>` : ""}</span>
                  </li>`
                )
                .join("")}
            </ul>
            <div class="quick-row" style="justify-content:flex-end;margin-top:14px">
              <button class="btn btn-ghost" onclick="document.getElementById('dupModalBackdrop').classList.add('hidden')">跳过，不重复下载</button>
              <button class="btn btn-amber" onclick="window.mdForceConfirmDuplicate()">仍要强制重新下载</button>
            </div>
          </div>
        `;
        document.getElementById("dupModalBackdrop").classList.remove("hidden");
        return;
      }
      state.queueView = "active";
      updateQueueFilterButtons();
      toast(`已加入并行下载队列：${payload.repo_id}`);
      activateTab("tab-downloads");
    } catch (err) {
      toast(err.message);
    }
  }

  window.mdForceConfirmDuplicate = async function () {
    const p = state.pendingDupPayload;
    document.getElementById("dupModalBackdrop").classList.add("hidden");
    if (p) {
      state.pendingDupPayload = null;
      await submitCreateTask(p);
    }
  };

  window.mdEnqueueInspected = async function () {
    if (!state.inspectedPlan) return;
    const cbs = document.querySelectorAll(".inspect-file-cb");
    const selectedFiles = [];
    cbs.forEach((cb) => {
      if (cb.checked) {
        const f = state.inspectedPlan.files[Number(cb.dataset.idx)];
        if (f) selectedFiles.push(f.rel_path);
      }
    });
    if (!selectedFiles.length) {
      toast("请至少勾选一个需要下载的文件");
      return;
    }
    const pref = document.getElementById("inspectPrefProvider").value;
    await submitCreateTask({
      repo_id: state.inspectedPlan.repoId,
      revision: state.inspectedPlan.revision,
      preferred_provider: pref,
      selected_files: selectedFiles,
    });
  };

  window.mdQuickCreateTask = async function (repoId, revision = "main", preferredProvider = "auto") {
    await submitCreateTask({
      repo_id: repoId,
      revision,
      preferred_provider: preferredProvider || "auto",
    });
  };

  window.mdSwitchTaskProvider = async function (taskId, newProvider) {
    try {
      await api(`/api/v1/tasks/${encodeURIComponent(taskId)}/action`, {
        method: "POST",
        body: JSON.stringify({ action: "switch_provider", preferred_provider: newProvider }),
      });
      const label = newProvider === "auto" ? "国内四源自动择优" : newProvider;
      toast(`已切换任务下载源为：${label}`);
      loadInitialStatus();
    } catch (err) {
      toast(err.message);
    }
  };

  window.mdTaskAction = async function (taskId, action) {
    try {
      await api(`/api/v1/tasks/${encodeURIComponent(taskId)}/action`, {
        method: "POST",
        body: JSON.stringify({ action }),
      });
      toast(`已执行操作：${action}`);
    } catch (err) {
      toast(err.message);
    }
  };

  // ── Hard VPN Gate Approval Modal ───────────────────────────────────────────
  window.mdOpenVpnGate = function (filterTaskId = null) {
    const approvals = state.pendingVpnApprovals || [];
    const targetList = filterTaskId ? approvals.filter((a) => a.task_id === filterTaskId) : approvals;
    const list = targetList.length ? targetList : approvals;
    if (!list.length) {
      toast("当前没有待审批的 VPN 请求");
      return;
    }

    const body = document.getElementById("vpnModalBody");
    body.innerHTML = list
      .map((a) => {
        const defaultCapMb = a.requested_vpn_bytes > 0
          ? Math.ceil((a.requested_vpn_bytes / (1024 * 1024)) * 1.1 + 16)
          : 512;
        const missingHtml = (a.missing_files || [])
          .map((mf) => `<li><code>${esc(mf.rel_path)}</code> — 仅剩差额 <strong>${fmtBytes(mf.remaining_bytes)}</strong></li>`)
          .join("");
        const reasonsHtml = Object.entries(a.domestic_failure_reasons || {})
          .map(([k, v]) => `<li><strong>${esc(k)}</strong>: ${esc(typeof v === "object" ? JSON.stringify(v) : v)}</li>`)
          .join("");

        return `
          <div class="task-card waiting-vpn">
            <h4>模型仓库：${esc(a.repo_id || a.task_id)}</h4>
            <p style="margin:6px 0;color:#fde68a">
              预计需消耗 VPN 差额流量：<strong>${a.requested_vpn_bytes > 0 ? fmtBytes(a.requested_vpn_bytes) : "先拉取几 KB 官方清单后再评估分块"}</strong>
            </p>
            <div style="font-size:12.5px;margin:8px 0">
              <strong>需走 VPN 的缺失部分（国内已下好的分块绝不重下）：</strong>
              <ul style="padding-left:18px;margin-top:4px">${missingHtml}</ul>
            </div>
            <div style="font-size:12px;color:var(--text-muted);margin:8px 0">
              <strong>国内四源失败原因记录：</strong>
              <ul style="padding-left:18px;margin-top:4px">${reasonsHtml}</ul>
            </div>
            <div class="quick-row" style="align-items:center;margin-top:10px">
              <span style="font-size:12.5px">本次批准 VPN 硬上限 (MB)：</span>
              <input type="number" id="vpnCapInput_${esc(a.approval_id)}" value="${defaultCapMb}" min="1" style="width:120px" />
              <button class="btn btn-amber" onclick="window.mdDecideVpn('${esc(a.approval_id)}','APPROVE')">批准本次走 VPN</button>
              <button class="btn btn-ghost" onclick="window.mdDecideVpn('${esc(a.approval_id)}','REJECT_RETRY_DOMESTIC')">拒绝 VPN·重试国内源</button>
              <button class="btn btn-danger" onclick="window.mdDecideVpn('${esc(a.approval_id)}','CANCEL')">取消下载</button>
            </div>
          </div>
        `;
      })
      .join("");

    document.getElementById("vpnModalBackdrop").classList.remove("hidden");
  };

  window.mdDecideVpn = async function (approvalId, decision) {
    const capEl = document.getElementById(`vpnCapInput_${approvalId}`);
    const maxMb = capEl ? Number(capEl.value) : null;
    try {
      await api(`/api/v1/vpn-approvals/${encodeURIComponent(approvalId)}/decide`, {
        method: "POST",
        body: JSON.stringify({ decision, approved_max_mb: maxMb }),
      });
      document.getElementById("vpnModalBackdrop").classList.add("hidden");
      toast(`已提交审批决定：${decision}`);
    } catch (err) {
      toast(err.message);
    }
  };

  // ── Task Detail Modal ──────────────────────────────────────────────────────
  window.mdShowTaskDetail = async function (taskId) {
    try {
      const data = await api(`/api/v1/tasks/${encodeURIComponent(taskId)}`);
      const t = data.task;
      document.getElementById("taskDetailTitle").textContent = `${t.repo_id} · 分片校验与事件流水`;
      const filesRows = (t.files || [])
        .map(
          (f) => `
          <tr>
            <td><code>${esc(f.rel_path)}</code></td>
            <td>${esc(f.status)}</td>
            <td>${fmtBytes(f.downloaded_bytes)} / ${fmtBytes(f.expected_size)} (${f.progress_percent}%)</td>
            <td>${esc(f.source_used || "--")}</td>
            <td><code>${esc((f.verified_sha256 || f.expected_sha256 || "").slice(0, 14))}...</code></td>
          </tr>
        `
        )
        .join("");

      const eventsHtml = (t.events || [])
        .map(
          (e) => `<div style="font-size:12px;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.05)">
            <span class="muted">[${esc(e.created_at)}]</span> <strong>[${esc(e.source)}]</strong> ${esc(e.message)}
          </div>`
        )
        .join("");

      document.getElementById("taskDetailBody").innerHTML = `
        <div>
          <h4>分片清单与 SHA-256 核验状态（共 ${(t.files || []).length} 个文件）</h4>
          <div class="ledger-table-wrap" style="margin-top:8px">
            <table class="data-table">
              <thead><tr><th>文件相对路径</th><th>状态</th><th>进度</th><th>命中源</th><th>SHA-256 前缀</th></tr></thead>
              <tbody>${filesRows}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h4>实时调度与源切换审计日志</h4>
          <div style="max-height:220px;overflow-y:auto;margin-top:6px;background:rgba(0,0,0,0.2);padding:8px 10px;border-radius:8px">${eventsHtml}</div>
        </div>
      `;
      document.getElementById("taskDetailBackdrop").classList.remove("hidden");
    } catch (err) {
      toast(err.message);
    }
  };

  // ── External Drive Offload Action ──────────────────────────────────────────
  window.mdStartOffload = async function (taskId) {
    const targetDir = document.getElementById("targetOffloadDir").value.trim();
    const mode = document.getElementById("offloadModeSelect").value;
    if (!targetDir) {
      activateTab("tab-vault");
      toast("请先选择或填写外接硬盘目标目录");
      return;
    }
    try {
      await api("/api/v1/storage/offload", {
        method: "POST",
        body: JSON.stringify({ task_id: taskId, target_base_dir: targetDir, mode }),
      });
      toast("已启动外接硬盘转存与二次 SHA-256 校验任务");
    } catch (err) {
      toast(err.message);
    }
  };

  // ── Settings & Master Ledger Staging ───────────────────────────────────────
  async function loadInitialStatus() {
    try {
      const data = await api("/api/v1/status");
      state.tasks = data.tasks || [];
      state.traffic = data.traffic || {};
      state.disk = data.disk || {};
      state.pendingVpnApprovals = data.pending_vpn_approvals || [];
      state.offloadJobs = data.offload_jobs || [];
      state.network = data.network || {};
      state.settings = data.settings || {};

      renderDrivesDropdown(data.drives || []);
      populateSettingsForm(data.settings || {}, (data.network && data.network.candidate_physical_nics) || []);
      renderTelemetry();
      loadLedgerStaging();
    } catch (err) {
      toast(`初始化状态加载失败: ${err.message}`);
    }
  }

  function populateSettingsForm(s, nics) {
    document.getElementById("setStagingDir").value = s.staging_dir || "D:\\新建文件夹";
    document.getElementById("setReserveGb").value = s.disk_reserve_gb || "20";
    document.getElementById("setVpnDailyMb").value = s.vpn_daily_limit_mb || "5120";
    document.getElementById("setMaxParallelTasks").value = s.max_concurrent_tasks || "2";
    document.getElementById("setDomRetryRounds").value = s.domestic_auto_retry_rounds || "5";
    document.getElementById("setDefaultFilePolicy").value = s.default_file_policy || "all";
    document.getElementById("setDirectConc").value = s.max_direct_concurrency || "4";
    document.getElementById("setEnforceGuard").checked = s.enforce_egress_guard !== "0";
    document.getElementById("setAutoArchive").checked = s.auto_archive_completed === "1";
    document.getElementById("hfTokenStatusHint").textContent = s.hf_token_configured
      ? `当前已保存 HF_TOKEN (${s.hf_token_masked})，输入框留空即保持原令牌不变`
      : "当前未配置 HF_TOKEN（公开非受限模型无需配置）";

    const nicSel = document.getElementById("setNicSelect");
    const opts = [`<option value="0">自动优选有真实网关的物理网卡 (推荐)</option>`].concat(
      nics.map(
        (n) =>
          `<option value="${n.if_index}">${esc(n.friendly_name)} (#${n.if_index}) · ${esc(n.description)} [${esc(n.ipv4_address)}]</option>`
      )
    );
    nicSel.innerHTML = opts.join("");
    nicSel.value = s.preferred_nic_index || "0";
  }

  async function loadLedgerStaging() {
    try {
      const data = await api("/api/v1/ledger/staging");
      document.getElementById("ledgerPathsBox").innerHTML =
        `JSON 快照：<code>${esc(data.json_snapshot_path)}</code><br/>CSV 快照：<code>${esc(data.csv_snapshot_path)}</code>`;
      const recs = data.records || [];
      const wrap = document.getElementById("ledgerRecordsTableWrap");
      if (!recs.length) {
        wrap.innerHTML = `<div class="empty-state">尚无待同步主账记录（模型完成校验后自动生成）。</div>`;
        return;
      }
      wrap.innerHTML = `
        <table class="data-table">
          <thead><tr><th>模型完整仓库ID</th><th>Commit</th><th>体积(GB)</th><th>架构/层/维度</th><th>当前存储状态</th><th>VPN消耗</th></tr></thead>
          <tbody>
            ${recs
              .map(
                (r) => `
              <tr>
                <td><strong>${esc(r.repo_id)}</strong></td>
                <td><code>${esc((r.commit_sha || "").slice(0, 8))}</code></td>
                <td>${r.size_gb}</td>
                <td>${esc(r.model_type || "-")} / ${r.num_hidden_layers ?? "-"}L / ${r.hidden_size ?? "-"}</td>
                <td>${esc(r.availability_status)}</td>
                <td>${fmtBytes(r.vpn_bytes_used)}</td>
              </tr>
            `
              )
              .join("")}
          </tbody>
        </table>
      `;
    } catch (_) {}
  }

  // ── WebSocket Live Telemetry Connection ────────────────────────────────────
  function connectWebSocket() {
    const ws = new WebSocket(`${WS_ORIGIN}/ws/telemetry`);
    const pill = document.getElementById("wsStatusPill");
    const txt = document.getElementById("wsStatusText");

    ws.onopen = () => {
      pill.classList.add("connected");
      txt.textContent = "实时遥测在线 (450ms)";
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "telemetry" && msg.data) {
          state.tasks = msg.data.tasks || [];
          state.traffic = msg.data.traffic || {};
          state.disk = msg.data.disk || {};
          state.pendingVpnApprovals = msg.data.pending_vpn_approvals || [];
          state.offloadJobs = msg.data.offload_jobs || [];
          if (msg.data.network) {
            state.network.active_physical_nic = msg.data.network.active_physical_nic;
            state.network.egress_status = msg.data.network.egress_status;
          }
          renderTelemetry();
        }
      } catch (_) {}
    };
    ws.onclose = () => {
      pill.classList.remove("connected");
      txt.textContent = "遥测重连中...";
      setTimeout(connectWebSocket, 2000);
    };
  }

  // ── Tab & Event Bindings ───────────────────────────────────────────────────
  function activateTab(tabId) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabId);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === tabId);
    });
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  document.getElementById("btnProbeEgress").addEventListener("click", async () => {
    toast("正在通过物理网卡发送 <1KB 国内归属地出口校验探针...");
    try {
      const res = await api("/api/v1/net/probe-egress", { method: "POST", body: "{}" });
      if (res.egress) state.network.egress_status = res.egress;
      renderTelemetry();
      toast(res.ok ? "直连出口校验通过：确认为国内运营商直连！" : `熔断告警：${res.error}`);
    } catch (err) {
      toast(err.message);
    }
  });

  document.getElementById("btnQuickInspect").addEventListener("click", () => {
    const repo = document.getElementById("quickRepoInput").value.trim();
    const rev = document.getElementById("quickRevInput").value.trim() || "main";
    const pref = document.getElementById("quickPrefProvider").value || "auto";
    if (!repo) return toast("请填写 Org/Model 仓库标识");
    window.mdInspectRepo(repo, rev, "", pref);
  });

  document.getElementById("btnQuickEnqueue").addEventListener("click", () => {
    const repo = document.getElementById("quickRepoInput").value.trim();
    const rev = document.getElementById("quickRevInput").value.trim() || "main";
    const pref = document.getElementById("quickPrefProvider").value || "auto";
    if (!repo) return toast("请填写 Org/Model 仓库标识");
    window.mdQuickCreateTask(repo, rev, pref);
  });

  document.getElementById("btnFuzzySearch").addEventListener("click", doFuzzySearch);
  document.getElementById("fuzzySearchInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") doFuzzySearch();
  });

  document.getElementById("btnOpenVpnModal").addEventListener("click", () => window.mdOpenVpnGate(null));
  document.getElementById("btnCloseVpnModal").addEventListener("click", () =>
    document.getElementById("vpnModalBackdrop").classList.add("hidden")
  );
  document.getElementById("btnCloseTaskDetail").addEventListener("click", () =>
    document.getElementById("taskDetailBackdrop").classList.add("hidden")
  );
  document.getElementById("btnCloseDupModal").addEventListener("click", () =>
    document.getElementById("dupModalBackdrop").classList.add("hidden")
  );

  function updateQueueFilterButtons() {
    document.querySelectorAll(".q-filter-btn").forEach((b) => {
      const active = b.dataset.qview === state.queueView;
      b.classList.toggle("active", active);
      b.classList.toggle("btn-primary", active);
      b.classList.toggle("btn-ghost", !active);
    });
  }

  document.querySelectorAll(".q-filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.queueView = btn.dataset.qview;
      updateQueueFilterButtons();
      renderTasksList();
    });
  });

  document.getElementById("btnArchiveFinished").addEventListener("click", async () => {
    try {
      const res = await api("/api/v1/tasks/archive-finished", { method: "POST", body: "{}" });
      toast(`已将 ${res.archived_count} 条已完成/已取消记录收纳至归档列表`);
    } catch (err) {
      toast(err.message);
    }
  });

  document.getElementById("btnReconcileDisk").addEventListener("click", async () => {
    try {
      const res = await api("/api/v1/storage/reconcile", { method: "POST", body: "{}" });
      const r = res.report;
      toast(
        `账实盘点完成：已核实本地在库 ${r.verified_local_count} 个，物理缺失 ${r.missing_local_repos.length} 个，未登记野生目录 ${r.discovered_untracked_models.length} 个`
      );
    } catch (err) {
      toast(err.message);
    }
  });

  document.getElementById("btnRefreshDrives").addEventListener("click", async () => {
    const data = await api("/api/v1/storage/drives");
    renderDrivesDropdown(data.drives || []);
    toast("已刷新磁盘与外接移动硬盘列表");
  });

  document.getElementById("btnRefreshLedger").addEventListener("click", loadLedgerStaging);

  // ── Batch Fuzzy Import & Auto-Checklist Logic ──────────────────────────────
  const batchTextarea = document.getElementById("batchRawTextarea");
  const batchCounter = document.getElementById("batchLineCounter");

  function updateBatchCounter() {
    const raw = (batchTextarea.value || "").trim();
    if (!raw) {
      batchCounter.textContent = "待解析：0 条";
      return;
    }
    const approx = raw
      .split(/[\r\n,，;；]+/)
      .map((x) => x.trim())
      .filter((x) => x && !x.startsWith("#")).length;
    batchCounter.textContent = `预计识别输入：约 ${approx} 条`;
  }

  batchTextarea.addEventListener("input", updateBatchCounter);

  document.getElementById("btnJumpBatchTab").addEventListener("click", () => {
    activateTab("tab-batch");
    batchTextarea.focus();
  });

  document.getElementById("btnBatchClear").addEventListener("click", () => {
    batchTextarea.value = "";
    state.batchChecklist = null;
    updateBatchCounter();
    document.getElementById("batchChecklistContainer").innerHTML = "";
  });

  document.getElementById("batchFileInput").addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const content = String(reader.result || "");
      batchTextarea.value = batchTextarea.value
        ? `${batchTextarea.value.trim()}\n${content}`
        : content;
      updateBatchCounter();
      toast(`已导入文件 ${file.name}，可点击生成清单或一键直接开始下载`);
    };
    reader.readAsText(file, "utf-8");
    ev.target.value = "";
  });

  function batchStatusBadge(status) {
    switch (status) {
      case "READY_HIGH":
        return `<span class="badge badge-direct">🟢 高置信匹配·待下载</span>`;
      case "READY_AMBIGUOUS":
        return `<span class="badge badge-vpn">🟡 模糊匹配·可切换备选</span>`;
      case "SKIP_DUPLICATE":
        return `<span class="badge badge-blue">⏭️ 本地/总账已存在·默认跳过</span>`;
      case "SKIP_BATCH_DUP":
        return `<span class="badge badge-muted">同批重复·已合并</span>`;
      case "UNRESOLVED":
        return `<span class="badge badge-err">❌ 未搜到·可手填 Org/Model</span>`;
      default:
        return `<span class="badge badge-muted">${esc(status)}</span>`;
    }
  }

  function renderBatchChecklist(cl, autoStartedCount = null) {
    state.batchChecklist = cl;
    const box = document.getElementById("batchChecklistContainer");
    if (!cl || !cl.items || !cl.items.length) {
      box.innerHTML = `<div class="empty-state">未识别到有效的模型名称，请检查输入格式。</div>`;
      return;
    }

    const bannerHtml =
      autoStartedCount !== null
        ? `<div class="egress-banner ok" style="font-size:13.5px;padding:10px 14px;margin-bottom:12px">
             🚀 <strong>批量自动建单并启动成功！</strong> 共识别 <strong>${cl.total_inputs}</strong> 条输入：
             已自动入队开始并行下载 <strong>${autoStartedCount}</strong> 个新模型，
             自动跳过已存在/重复模型 <strong>${cl.duplicate_count}</strong> 个，
             未搜到 <strong>${cl.unresolved_count}</strong> 个。
             <button class="btn btn-xs btn-primary" style="margin-left:10px" onclick="document.querySelector('[data-tab=tab-downloads]').click()">前往查看实时下载进度 →</button>
           </div>`
        : `<div class="egress-banner ok" style="font-size:13px;padding:9px 14px;margin-bottom:12px">
             清单解析完成：共 <strong>${cl.total_inputs}</strong> 条输入 ·
             新模型待下载 <strong>${cl.ready_count}</strong> 个 ·
             已有记录自动跳过 <strong>${cl.duplicate_count}</strong> 个 ·
             未命中 <strong>${cl.unresolved_count}</strong> 个。您可在下方微调勾选或切换备选仓库后一键开下。
           </div>`;

    const rowsHtml = cl.items
      .map((it, idx) => {
        const alts = it.alternatives || [];
        let repoSelectorHtml = "";
        if (alts.length > 0) {
          const optionsHtml = alts
            .map(
              (a) =>
                `<option value="${esc(a.repo_id)}" ${a.repo_id === it.matched_repo_id ? "selected" : ""}>${esc(a.repo_id)} (匹配度 ${a.match_score} · 源 ${(a.available_sources || []).join("/")}${a.gated ? " · Gated" : ""})</option>`
            )
            .join("");
          repoSelectorHtml = `<select class="batch-repo-select" data-idx="${idx}">${optionsHtml}</select>`;
        } else {
          repoSelectorHtml = `<input type="text" class="batch-repo-manual" data-idx="${idx}" value="${esc(it.matched_repo_id || "")}" placeholder="未搜到，可手动输入精确 Org/Model" />`;
        }

        const srcTags = renderSourceLinkBadges(
          it.available_sources || [],
          it.matched_repo_id || "",
          it.provider_repo_map || {},
          Boolean(it.matched_repo_id)
        );

        const batchGlobalPref = document.getElementById("batchPrefProvider").value || "auto";
        const rowDefaultPref =
          batchGlobalPref !== "auto"
            ? batchGlobalPref
            : it.gated &&
              !(state.settings && state.settings.hf_token_configured) &&
              (it.available_sources || []).includes("modelscope")
            ? "modelscope"
            : "auto";

        return `
          <tr>
            <td style="width:42px;text-align:center">
              <input type="checkbox" class="batch-item-cb" data-idx="${idx}" ${it.selected && autoStartedCount === null ? "checked" : ""} />
            </td>
            <td style="width:18%"><strong>${esc(it.raw_query)}</strong></td>
            <td style="width:32%">${repoSelectorHtml}</td>
            <td style="width:16%">
              ${
                autoStartedCount === null
                  ? `<select class="compact-prov-select batch-row-prov" data-idx="${idx}" title="单独指定该模型的下载源">
                       ${buildProviderSelectOptions(rowDefaultPref, it.available_sources || [])}
                     </select>`
                  : `<span class="badge badge-muted">${esc(rowDefaultPref === "auto" ? "四源自动择优" : rowDefaultPref)}</span>`
              }
            </td>
            <td style="width:18%">${batchStatusBadge(it.status)}<div id="batchSrcLinks-${idx}" class="cand-tags" style="margin-top:5px">${srcTags}</div></td>
            <td class="muted">${esc(it.note || "")}</td>
          </tr>
        `;
      })
      .join("");

    box.innerHTML = `
      <div class="search-box-card">
        ${bannerHtml}
        ${
          autoStartedCount === null
            ? `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px">
                 <div class="task-actions">
                   <button class="btn btn-xs btn-ghost" onclick="window.mdBatchToggleAll(true)">全选有效项</button>
                   <button class="btn btn-xs btn-ghost" onclick="window.mdBatchToggleAll(false)">全部取消</button>
                 </div>
                 <button class="btn btn-success" onclick="window.mdCommitBatchChecklist()">✅ 确认清单并全部开始下载</button>
               </div>`
            : ""
        }
        <div class="ledger-table-wrap" style="max-height:520px">
          <table class="data-table">
            <thead>
              <tr>
                <th>选择</th>
                <th>原始模糊输入词</th>
                <th>自动匹配仓库（可下拉切换 Top-5 备选）</th>
                <th>下载源选择</th>
                <th>状态与直达链接</th>
                <th>查重与说明</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>
    `;

    // Dynamically refresh source jump links when user switches Top-5 dropdown or edits manual repo input
    box.querySelectorAll(".batch-repo-select").forEach((sel) => {
      sel.addEventListener("change", () => {
        const idx = Number(sel.dataset.idx);
        const item = (state.batchChecklist && state.batchChecklist.items[idx]) || {};
        const chosenAlt = (item.alternatives || []).find((a) => a.repo_id === sel.value);
        const linkWrap = document.getElementById(`batchSrcLinks-${idx}`);
        if (linkWrap && chosenAlt) {
          linkWrap.innerHTML = renderSourceLinkBadges(
            chosenAlt.available_sources || [],
            chosenAlt.repo_id,
            chosenAlt.provider_repo_map || {},
            true
          );
        }
        const rowProvSel = box.querySelector(`.batch-row-prov[data-idx="${idx}"]`);
        if (rowProvSel && chosenAlt) {
          rowProvSel.innerHTML = buildProviderSelectOptions(rowProvSel.value, chosenAlt.available_sources || []);
        }
      });
    });
    box.querySelectorAll(".batch-repo-manual").forEach((inp) => {
      inp.addEventListener("input", () => {
        const idx = Number(inp.dataset.idx);
        const val = inp.value.trim();
        const linkWrap = document.getElementById(`batchSrcLinks-${idx}`);
        if (linkWrap) {
          linkWrap.innerHTML = val.includes("/")
            ? renderSourceLinkBadges(["hf-mirror", "modelscope"], val, {}, true)
            : "";
        }
      });
    });
  }

  window.mdBatchToggleAll = function (checked) {
    document.querySelectorAll(".batch-item-cb").forEach((cb) => {
      cb.checked = checked;
    });
  };

  document.getElementById("btnBatchPreview").addEventListener("click", async () => {
    const raw = batchTextarea.value.trim();
    if (!raw) return toast("请先粘贴或从文件导入一系列模型名称");
    const box = document.getElementById("batchChecklistContainer");
    box.innerHTML = `<div class="empty-state">正在通过物理网卡直连并发检索国内四源，并联合核对本地暂存仓与离线总账快照...</div>`;
    try {
      const res = await api("/api/v1/batch/resolve", {
        method: "POST",
        body: JSON.stringify({ raw_text: raw }),
      });
      renderBatchChecklist(res.checklist, null);
    } catch (err) {
      box.innerHTML = `<div class="task-error">批量解析失败：${esc(err.message)}</div>`;
    }
  });

  document.getElementById("btnBatchAutoStart").addEventListener("click", async () => {
    const raw = batchTextarea.value.trim();
    if (!raw) return toast("请先粘贴或从文件导入一系列模型名称");
    const pref = document.getElementById("batchPrefProvider").value;
    const box = document.getElementById("batchChecklistContainer");
    box.innerHTML = `<div class="empty-state">正在自动模糊匹配最优仓库、剔除已下载重复项并批量建单启动下载...</div>`;
    try {
      const res = await api("/api/v1/batch/start", {
        method: "POST",
        body: JSON.stringify({ raw_text: raw, preferred_provider: pref }),
      });
      renderBatchChecklist(res.checklist, res.created_count);
      toast(`批量建单完成：已自动启动 ${res.created_count} 个模型下载任务！`);
    } catch (err) {
      box.innerHTML = `<div class="task-error">批量启动失败：${esc(err.message)}</div>`;
    }
  });

  window.mdCommitBatchChecklist = async function () {
    if (!state.batchChecklist) return;
    const pref = document.getElementById("batchPrefProvider").value;
    const itemsToSubmit = [];
    document.querySelectorAll(".batch-item-cb").forEach((cb) => {
      if (!cb.checked) return;
      const idx = Number(cb.dataset.idx);
      const orig = state.batchChecklist.items[idx];
      const selEl = document.querySelector(`.batch-repo-select[data-idx="${idx}"]`);
      const manEl = document.querySelector(`.batch-repo-manual[data-idx="${idx}"]`);
      const provEl = document.querySelector(`.batch-row-prov[data-idx="${idx}"]`);
      const repoId = (selEl ? selEl.value : manEl ? manEl.value : orig.matched_repo_id || "").trim();
      const rowPref = (provEl && provEl.value) ? provEl.value : pref;
      if (repoId && repoId.includes("/")) {
        itemsToSubmit.push({
          repo_id: repoId,
          raw_query: orig ? orig.raw_query : repoId,
          preferred_provider: rowPref,
        });
      }
    });
    if (!itemsToSubmit.length) {
      return toast("请至少勾选一个有效的 Org/Model 仓库");
    }
    try {
      const res = await api("/api/v1/batch/start", {
        method: "POST",
        body: JSON.stringify({ items: itemsToSubmit, preferred_provider: pref }),
      });
      toast(`已批量创建并启动 ${res.created_count} 个下载任务！`);
      activateTab("tab-downloads");
    } catch (err) {
      toast(err.message);
    }
  };

  document.getElementById("btnSaveSettings").addEventListener("click", async () => {
    const rawTok = document.getElementById("setHfToken").value.trim();
    const payload = {
      staging_dir: document.getElementById("setStagingDir").value.trim(),
      disk_reserve_gb: document.getElementById("setReserveGb").value,
      vpn_daily_limit_mb: document.getElementById("setVpnDailyMb").value,
      max_concurrent_tasks: document.getElementById("setMaxParallelTasks").value,
      domestic_auto_retry_rounds: document.getElementById("setDomRetryRounds").value,
      default_file_policy: document.getElementById("setDefaultFilePolicy").value,
      preferred_nic_index: document.getElementById("setNicSelect").value,
      max_direct_concurrency: document.getElementById("setDirectConc").value,
      enforce_egress_guard: document.getElementById("setEnforceGuard").checked ? "1" : "0",
      auto_archive_completed: document.getElementById("setAutoArchive").checked ? "1" : "0",
      hf_token: rawTok ? rawTok : "__KEEP__",
    };
    try {
      const data = await api("/api/v1/settings", { method: "POST", body: JSON.stringify(payload) });
      document.getElementById("setHfToken").value = "";
      populateSettingsForm(data.settings || {}, (data.network && data.network.candidate_physical_nics) || []);
      toast("系统设置已保存生效");
    } catch (err) {
      toast(err.message);
    }
  });

  loadInitialStatus();
  connectWebSocket();
})();

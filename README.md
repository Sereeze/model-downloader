# 开源模型自动下载与流量监控控制台 (`model_downloader` · V1)

本子项目隶属于 `xiandaob` 工作区，所有源码、依赖环境、私有运行库与测试 **100% 自治隔离在 `xiandaob/model_downloader/` 目录内**，默认监听 `127.0.0.1:18770`（避开现有模型库服务的 `18765` 端口）。

## 核心特性

1. **纯程序确定性多源模糊搜索与批量模糊导入建单**：零大模型调用，并发检索 **ModelScope（魔搭）+ HF-Mirror + Gitee AI（模力方舟）+ 魔乐社区（Modelers.cn）** 及本地库存；支持一次性粘贴多行模糊名称、逗号/分号列表、Excel/Markdown 表格或上传 `.txt/.csv/.tsv/.md` 文件，自动并发去重、联合核对本地暂存仓与主账离线备份快照，支持**「一键自动解析并立即开始下载」**或**「先生成批量下载清单（可下拉切换 Top-5 备选）」**。
2. **Windows 全局 TUN 物理网卡直连隔离**：利用 Winsock `IP_UNICAST_IF (opt=31)` 在 `connect()` 前强绑定本机活动物理网卡（如 `WLAN`），配合直连国内公共 DNS / AliDNS DoH 443 绕过 `198.18.0.0/15` Fake-IP，并在大流量传输前执行 `<1KB` 国内出口归属地自检熔断锁，确保国内源下载 **0 字节穿行 VPN**。
3. **VPN 流量硬门控与双轨流量账本**：仅当国内四源全部失败时，将缺失分块/剩余字节挂起为 `WAITING_VPN_APPROVAL` 并弹窗告知精确差额流量；未经人工点击批准绝不发起代理连接，支持单次与单日 VPN 流量硬熔断上限。
4. **分块断点/跨源续传与三层完整性校验**：锁定远端 `Commit SHA`，基于 SQLite WAL 分块位图支持断电、断网及跨镜像源 `HTTP Range` 无缝续传；完成后依次执行 **字节长度核对 ➔ 流式 `SHA-256` 校验 ➔ 零显存 `Safetensors` 张量头边界结构自检**。
5. **本地暂存仓 (`D:\新建文件夹`) 与外接硬盘安全转存**：自动识别外接移动硬盘硬件卷序列号（防盘符漂移），支持断点续拷与**外接盘二次 `SHA-256` 核验 100% 通过后安全释放本地 `D:` 盘空间**。
6. **主账插件扩展槽 (`LedgerAdapter`)**：当前通过 `LocalSnapshotLedgerAdapter` 在 `data/ledger_staging/` 自动生成 JSON/CSV 待入账快照，后续可零侵入对接正式主账。

## 启动与测试

* **双击启动监控台**：双击 `start_downloader.bat`（自动打开 `http://127.0.0.1:18770`）
* **命令行启动**：
  ```powershell
  .\.venv\Scripts\python.exe -B backend\main.py --open-browser
  ```
* **运行全套自动化测试**：
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ```

# 期刊 PDF 下载器（AIAA ARC / Journal of Aircraft）

直接给 DOI 或文章 URL，把官方 PDF 下到一个扁平的 `downloads\` 目录；不分主题、不建子目录、不写 Obsidian 笔记。

## 用法

在 PowerShell 里：

```powershell
cd D:\Literature-Vault\journal-downloader
node download.js 10.2514/1.C038430
```

- 可以一次给多个：`node download.js 10.2514/1.C038430 10.2514/1.C037168`
- 也可以给一个文本文件（每行一个 DOI / URL，`#` 开头为注释）：`node download.js dois.txt`
- 已存在有效 PDF 时跳过；加 `--force` 重新下载。
- 输出文件名 = DOI 把 `/` 换成 `_`，例如 `10.2514_1.C038430.pdf`，默认在 `downloads\`，用 `--out <目录>` 可以改。
- 完整的选项见 `node download.js --help`。

## 登录态（Cookie）

脚本不读取也不再导出明文 Cookie，而是通过 Chrome DevTools 协议（CDP）接管一个真实 Chrome：直接使用
`D:\3D\Projects\web\chrome-profile` 里你现有的 AIAA 登录态。

### 普通 PowerShell / 资源管理器中直接运行

`node download.js <DOI>` 发现 9222 端口上没有调试 Chrome 时，会**自动**用上面的配置目录启动 Chrome 下完关闭。
（需要 Windows 能正常启动 Chrome；在 DSH 会话的沙箱里不行，见下。）

### 在 DSH 里运行

DSH 沙箱禁止子进程创建 Chrome 需要的命名管道，所以先由你在普通 PowerShell 里启动一次：

```powershell
cd D:\Literature-Vault\journal-downloader
.\start-chrome.ps1
node download.js 10.2514/1.C038430
```

或者直接双击 `download.bat <DOI>`（若脚本自己启动不了浏览器，先运行 `start-chrome.ps1`）。

### 一个重要的网络发现

- 系统代理（HKCU Internet Settings）目前是 `192.168.3.43:7890`，它的出口 IP 是 `216.106.181.128`：走它访问 AIAA 会变成 **No Access**（没有机构订阅）。
- 直连（绕过代理）出口是本校 IP `113.140.3.73`：AIAA 文章页显示 **Brought to you by Northwestern Polytechnic University / Full Access**，PDF 可下。
- 所以脚本自己启动 Chrome 时固定加了 `--no-proxy-server`；`start-chrome.ps1` 也加了。
- 如果复用一个已经在运行、且开着系统代理的 Chrome（9222），会显示 No Access；先关掉它再让脚本自己启动。

## 已验证

| DOI | 期刊 | 结果 |
| --- | --- | --- |
| 10.2514/1.C038430 | Journal of Aircraft | 14.36 MB PDF，直连机构访问 Full Access |
| 10.2514/1.C037168 | Journal of Aircraft | 5.75 MB PDF，自动启动 Chrome 路径成功 |

## 其他出版社

当前主目标是 AIAA ARC（AIAA Journal、Journal of Aircraft、Journal of Spacecraft and Rockets 等都走同一套 `arc.aiaa.org/doi/...` 页面）。如果给的是非 AIAA 的 DOI/URL，脚本会打开页面，仅在页面公开提供 `citation_pdf_url` / PDF 链接时才顺带尝试。ScienceDirect 等站点目前有独立的 Cloudflare 人机验证，未做专门适配。

## 文件

- `download.js` — 主程序
- `download.bat` — 双击/命令行包装
- `start-chrome.ps1` — 在 DSH 外用你的配置目录直连启动调试 Chrome
- `downloads\` — PDF 输出目录（含 `_manifest.jsonl`，每次下载/跳过的记录）

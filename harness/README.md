# dsv41：在 Mac 终端里用 Claude Code 驱动本地 DeepSeek-V4.1-Flash

使用报告与完整指南（263.77 GiB 压缩版 + Claude Code 配置、用法、速度、长上下文、验收与限制，2026-12-22）：[`mac-deploy-tests/DSV41_USAGE_REPORT.html`](../mac-deploy-tests/DSV41_USAGE_REPORT.html)。历史架构总报告（2026-11-24）：[`mac-deploy-tests/DSV41_MAC_REPORT.html`](../mac-deploy-tests/DSV41_MAC_REPORT.html)。

一条命令：`dsv41`。它会先确认本地模型服务在跑（没跑就在后台启动），然后在**当前目录**启动 **Claude Code**（`claude`），指向本机 `DeepInfer-Mac` 的 Anthropic Messages 兼容端点（`http://127.0.0.1:8000`），使用独立的 `CLAUDE_CONFIG_DIR=~/Models/claude-code`（完全不影响你日常云端 `~/.claude` 配置）。

```
dsv41 [--effort E]        在当前目录启动 Claude Code（需要时自动在后台启动模型服务）
dsv41 -p "问题"            非交互单次提问后退出（所有 Claude Code 原生参数直接透传）
dsv41 --resume [id]       继续历史会话（或 dsv41 -c 继续本目录最近一次会话）
dsv41 --read-only         只读计划模式（--permission-mode plan）
dsv41 --full-access       跳过权限确认（--permission-mode bypassPermissions）
dsv41 --browser           额外挂载本机可登录 Chrome 浏览器 MCP（需 tools-venv）
dsv41 --no-web            不挂载本机搜索 MCP
dsv41 serve [--lossless] [--cache-gb N] [--effort E]   只启动模型服务（后台）
dsv41 stop | restart [同 serve 的参数] | status | log
dsv41 test [--quick]      Claude Code + DeepInfer-Mac 端到端验收测试（结果写到 ~/Models/logs/claude-code/）
dsv41 dsh | web           旧版 DeepSeek Harness 可选入口（仅当本机仍保留 ~/Models/dsh/venv 时可用）
```

`--effort` 是推理强度：`off | low | medium | high | xhigh | max`，默认 `low`；会话内仍可用 `/effort` 随时切换。

### Claude Code 本地化关键配置（由 `dsv41` 自动注入）
- **完全隔离配置**：`CLAUDE_CONFIG_DIR=~/Models/claude-code`，首次启动自动写入 `.claude.json`（跳过主题/登录向导）与 `settings.json`，绝不改动 `~/.claude`。
- **模型与窗口**：`ANTHROPIC_BASE_URL=http://127.0.0.1:8000`、`ANTHROPIC_MODEL=deepseek-flash`（同时映射 Sonnet/Opus/Haiku/Subagent 别名）、`CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144`（80% 自动压缩）、`CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384`；服务端额外实现 `/v1/messages/count_tokens`、`claude-*` 别名回落及 `redacted_thinking` / 服务端工具兼容归一化。
- **保护单槽前缀缓存**：默认权限模式为 `acceptEdits`（避免 Claude Code 默认 `auto` 模式的后台安全分类器挤占本地唯一 KV 槽），关闭后台会话标题、提示预测、离席摘要、遥测与自动记忆；启用 `--exclude-dynamic-system-prompt-sections` 与精简工具描述（`CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT=1`），默认工具集为 `Bash,Read,Edit,Write,Glob,Grep,WebFetch` + 本地 `mcp__web__search`（使用 `~/Models/claude-code/tools-venv`，共约 7.3K token，可通过 `--tools default` 打开全部内置工具）。
- **长 prefill 超时保护**：`API_TIMEOUT_MS=1800000`（30 分钟），关闭流式空闲看门狗，避免本地长上下文 prefill 被误判超时。

---

## 以下为原 DeepSeek Harness 部署与长上下文测试记录（历史参考）

## 一键部署（新 Mac）

```sh
curl -fsSL https://raw.githubusercontent.com/longcheng-nv/TensorRT-LLM/deepinfer-mac-dsv41-flash/harness/install.sh | bash
```

装在 `~/Models` 下（`DSV41_ROOT` 可改），整个过程：

1. **预检：** Apple Silicon、macOS 14+、内存 ≥ 32 GB（验证机是 48 GB）、Xcode 命令行工具。
2. **装 uv。**
3. **代码：** 克隆本分支到 `DeepInfer-Mac`。
4. **引擎环境：** 版本按 `harness/constraints-engine.txt` 锁定。
5. **DeepSeek Harness 环境：** 使用 `install_dsh.sh` 安装 0.3.0-rc.2，Python 与 npm 依赖分别记录在 `constraints-dsh.txt`、`dsh-runtime/package-lock.json`，然后链接 `~/.local/bin/dsv41`。
6. **转换模型：** 从 Hugging Face 流式读取官方 FP8 权重（约 510 GB，不落盘），写出约 338 GB，按 20–35 MB/s 的网络约需 5–8 小时。要求接电源、不在 iPhone 热点上，默认绕过 shell 代理。
7. **验收：** `dsv41 test --quick`。

注意：
- **可以反复运行。** 已完成的步骤会跳过，模型转换断点续传，中断后再跑同一条命令即可。
- **磁盘空间。** 至少需要约 360 GB。
- **只装代码和环境。** 用 `DSV41_SKIP_MODEL=1` 跳过模型（比如先装好，晚上接电源再转模型）。
- **其他环境变量**（代理、电池、工作线程数等）见 `install.sh` 开头。

## 在终端里怎么用

在 `dsv41>` 后编辑问题。支持括号粘贴（bracketed paste）的终端会把粘贴的多行文字放进同一条草稿，保留缩进和空行。检查后按 Enter 发送。多行草稿整体作为提示词，只有单行输入才执行本地斜杠命令。

| 按键 | 操作 |
|---|---|
| Cmd+C / Cmd+V | 复制终端中用鼠标选中的文字、粘贴文字 |
| Ctrl+V | 从 macOS 剪贴板粘贴文字，或给当前草稿添加图片 |
| Shift+← / Shift+→ | 选中草稿中的文字，再粘贴可替换选区 |
| Backspace（Mac 的 ⌫）或 Ctrl+H | 删除光标左边的一个字符。在整条草稿开头按退格可移除最后一张剪贴板图片 |
| Fn+Delete（⌦） | 删除光标右边的一个字符 |
| ← / →，Ctrl+A / Ctrl+E | 左右移动，跳到当前行首或行尾 |
| ↑ / ↓，Ctrl+R | 行间移动，到首末行后翻历史。Ctrl+R 搜索历史 |
| Ctrl+J、Esc 后按 Enter，或手打单个 `\` 后按 Enter | 插入换行，继续编辑 |
| Ctrl+C | 编辑时取消草稿，生成时中断请求并恢复会话 |
| Ctrl+D | 草稿为空时退出。有内容时向右删除 |

如果终端把 ⌫ 映射成了向前删除（发送 `ESC [ 3 ~`），可用 `DSV41_BACKSPACE=delete dsv41` 让该序列也向左删。此时仍可用 Ctrl+D 向右删。终端未启用括号粘贴时，粘贴中的回车可能会发送消息。

- **直接输入问题。** 回答是边生成边显示的：灰字是思考，白字是回答，青色 `⚙ bash: …` 是 agent 执行的命令，`│` 后面是命令输出。
- **拖文件进来。** 从 Finder 把文件拖进 Terminal 窗口，会插入路径（空格转义成 `\ `，或者带引号），`dsv41` 都能识别：
  - 图片（png/jpg/gif/webp/heic…）会作为图片附上，模型能直接看到。
  - 视频和音频会在本机抽帧、转写和分析声音，详见下方的“视频和音频”。
  - 其他文件只把路径整理好留在文字里，agent 可用 bash 自己去读。
  - 同一行可以拖多个文件，再接着写问题。
- **用 `@` 引用文件。** 语法沿用 DeepSeek Harness 的：`@path`，路径有空格时写 `@"path"`，相对路径从工作目录算起。引用的内容会随问题一起发给模型，省掉 agent 再读一次文件的那一步（在约 10 tok/s 下大约省 5–10 s）。
  - **补全：** 按 Tab。`@ma<Tab>` 按文件名在工作目录里查找（Git 仓库里包括已跟踪文件和未忽略的新文件），`@src/<Tab>` 按路径补全。
  - **文本文件：** 内容内联，超过约 48 KB 只附开头（`DSV41_MENTION_MAX_BYTES` 可调）；`@file.py:40-80` 只附这几行。带空格的路径也可以写成 `@"示例 目录/文件.txt":2-4`。
  - **目录：** `@src/` 附上两层目录树。
  - **图片：** `@shot.png` 直接给模型看。
  - **视频和音频** 支持 `@demo.mov` 和 `@"项目 会议.m4a"`，处理方式和拖入相同。
  - **其他二进制文件** 只传路径。
- **粘贴图片。** 用 `Ctrl+Shift+Cmd+4` 截图到剪贴板，或从预览、网页复制图片，然后在 `dsv41>` 按 **Ctrl+V**。看到 `[图片 1]` 后继续写问题，按 Enter 一起发出。可以重复复制和粘贴来添加多张图片。Ctrl+C 会连同草稿一起取消。Cmd+V 由终端处理，只有图片时可能不会向程序发送任何按键。
  - 支持剪贴板 PNG、JPEG、TIFF。也可在 Finder 中选一张或多张本地图片，按 Cmd+C，再回终端按 Ctrl+V。非图片文件会插入路径。终端粘贴的完整图片路径（含空格）或本地 `file://` 地址也可以单独放一行。
  - 也可以输入 `/paste 这个报错是什么意思？` 直接发送剪贴板里的图片。只有文字时会提示没有图片。这个命令在按 Enter 时读取剪贴板，Ctrl+V 在按键时就保存图片内容。图片不会写入输入历史，发送后仍会随会话保存。
- **复制回答。** 输入 `/copy` 将本次交互中当前会话最近的回答正文复制到 macOS 剪贴板，不带推理过程、工具日志和耗时。切换会话后需先收到新回答。
- **联网。** 直接说"搜索一下…""读一下这个网址…"就行，agent 会自己选工具：
  - **搜索：** `mcp__web__search`，查 Bing，失败时退到 DuckDuckGo，不需要 API key，也不经过 DeepSeek 云端。
  - **读网页：** `web_fetch` 是 DeepSeek Harness 自带的工具，走本机匿名 HTTP，得到的是网页正文。
  - **需要登录的网站：** `mcp__browser__*`。agent 会弹出一个**专用的 Chrome 窗口**（配置在 `~/Models/dsh/browser-profile`，和你日常用的 Chrome 分开）。遇到登录页时终端会提示 🔐，你在这个窗口里自己登录（密码和两步验证都不经过模型，往密码框输入会被拒绝），agent 等你登录完成后接着读页面、点击、填表、截图（截图模型直接能看）。登录状态保存在这个配置里，下次不用重新登录；会话结束时窗口会关闭。
  - **安全约束：** 工具说明里要求 agent 在付款、发消息、删除这类不可逆的提交之前先问你。窗口是可见的，它做了什么你都能看到。只想让它看不想让它点，用 `DSV41_BROWSER_ACTIONS=0`。
  - **关掉浏览器工具：** `dsv41 --no-browser` 或 `/browser off`，每个新会话的提示少约 740 token。
  - **已知限制：** 部分网站（比如 Google 账号）会拒绝在自动化控制的浏览器里登录。
- **它能动哪些文件。**
  - 默认只能**写**启动时所在的目录和 `/tmp`，这是 macOS 沙箱（Seatbelt）强制的；**读**不受限制。
  - 想让它改别处的文件，就到那个目录里启动 `dsv41`；确实需要不受限制时用 `dsv41 --full-access`；只想让它看不想让它改，用 `--read-only`。
- **审批。** 需要授权时，在提示后单独回答 `y`、`yes` 或 `是`。直接按回车或 Ctrl+C 会拒绝。非交互输入自动拒绝审批。
- **命令：** `/help` `/new` `/sessions` `/resume [序号|id]` `/effort off|low|high|max` `/img <路径> [问题]` `/video <路径> [问题]` `/audio <路径> [问题]` `/paste [问题]` `/copy` `/stats` `/exit`。

### 视频和音频

在 **`dsv41>` 终端** 中，从 Finder 拖入本地文件，或在 Finder 按 Cmd+C，回终端按 **Ctrl+V** 插入路径。可继续编辑，按 Enter 才读取文件。支持同时附多份素材和图片。常用格式包括 MP4、MOV、MKV、WebM、M4A、MP3、WAV、FLAC、OGG、Opus 和 AIFF。带空格的完整路径或本地 `file:///` 地址可以单独占一行。

```text
/video "演示 1.mov" 根据画面和旁白，列出每步操作及大致时间
/audio "周会.m4a" 整理决定、负责人和截止时间，注明对应时间段
@片段.mp4 @录音.wav 两份材料的表述是否一致？
```

也可直接在 shell 运行。文件参数可重复，只附给第一条问题。省略 `-p` 时默认概括内容。

```sh
dsv41 --audio "周会.m4a" -p "请提取待办"
dsv41 --video "演示 1.mov" --image 参考.png -p "检查最终画面和参考图的差异"
```

**新机安装**需要 Xcode 命令行工具、CMake 和带 ffprobe 的 FFmpeg（建议 6.1 以上）。装好 dsv41 后执行 `dsv41 media-install`，也可在首次运行 `install.sh` 时设置 `DSV41_INSTALL_MEDIA=1`。安装器校验下载的 SHA-256，在 `~/Models/dsh/media` 下构建 whisper.cpp 和 Apple SoundAnalysis 辅助程序，安装 Whisper large-v3-turbo Q5_0（约 547 MiB）及 Silero VAD。可用 `DSV41_MEDIA_DIR` 指定安装和运行目录。视频抽帧只需要 FFmpeg 和 ffprobe。

**模型能看到的内容**包括抽样图片、时间戳、第一条音轨的转写、单声道电平和声音分类结果。模型没有直接接收连续视频或原始波形。短暂动作可能漏掉，转写可能听错人名，声音分类是 2 秒窗口的估计，不能据此精确定位声音起止或确认说话人身份。若音轨处理失败，视频保留画面并提示，纯音频会停止发送。解析在本机进行，临时 WAV 和识别文件会在处理完各段后删除。发送后的图片和转写会随本地会话保存。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `DSV41_VIDEO_FRAMES` | 8 | 每条消息的视频帧总上限。按时长均匀采样，未知时长取首帧。每帧长边最多 768 像素，连同其他图片最多 20 张 |
| `DSV41_AUDIO_SECONDS` | 3600 | 每条消息的音频处理秒数，在有音轨的文件间均分。设为 0 时可只看视频画面 |
| `DSV41_TRANSCRIPT_CHARS` | 48000 | 含时间戳的转写字符上限，在音轨间均分。超限会提示 |
| `DSV41_WHISPER_LANG` | auto | 自动检测语种，也可指定 `zh` 或 `en` |
| `DSV41_SOUND_EVENTS` | 1 | 用系统 SoundAnalysis 分类声音，每份素材最多列出 32 段。设为 0 关闭分类 |

处理长录音时每 10 分钟分一段，按 Ctrl+C 可取消。看完视频后可用 `/new` 开始新会话，避免后续问题重复处理图片。此功能仅接入终端，Web UI 和推理 API 的输入格式保持原样。

### 推理强度（`--effort` / `/effort`）

| 强度 | 说明 |
|---|---|
| `off` | 不思考，最快 |
| `low`（默认） | 简短思考，交互使用合适 |
| `high` / `max` | 思考更充分，适合复杂任务。但在约 10 tok/s 下，几百到上千 token 的思考就是一两分钟 |

在哪里设：
- **终端 agent：** 启动时 `dsv41 --effort high`（或环境变量 `DSV41_EFFORT=high`），会话里随时 `/effort max`。上下文压缩时写摘要的请求也用这个强度：强度写在系统提示的第一行（`Reasoning Effort: 50`），用同一个强度才能复用服务端已经算好的整段对话。
- **浏览器界面：** `dsv41 web --effort high` 设界面的默认强度，界面里仍然可以改。
- **API（`dsv41 serve`）：** 请求自己指定强度：Chat Completions 用 `reasoning_effort`，Messages 用 `output_config.effort`，Responses 用 `reasoning.effort`（`none` 表示不思考）。请求没指定时 API 默认是 `high`；`dsv41 serve --effort low` 把这个默认值改成 `low`（`off` = 默认不思考）。明确写了强度、或者明确开关思考的请求不受影响。服务已在运行时用 `dsv41 restart --effort low`，`dsv41 status` 会显示当前的默认值。

### 长任务：上下文窗口和自动压缩

- **窗口。** agent 按 256K token 规划上下文（`DSV41_CONTEXT` 或 `dsv41 --context`，默认 262144；2026-12-01 之前是 128K）。服务端接受到 1M（模型本身的窗口：官方训练和评测都到 1M，YaRN 从 64K 放大 16 倍），其他窗口见下面“更大的窗口”。本机检查（`mac-deploy-tests/long_context_check.py`，2026-11-29，fast 模式）：约 107K token 的提示（本仓库的源码）里插了 5 条事实，其中两条在 64K 之后（73K、85K），模型全部按顺序找回；反向查找和关于末尾源码的提问也都答对。冷读入 107K 用了 804 秒（133 tok/s），接着同一会话的下一轮复用了全部前缀，12 秒就开始回答；这么长的上下文里生成约 8–9 tok/s。
- **自动压缩。** 每次调用模型之前，harness 用服务端报告的 token 数估算当前上下文，超过阈值时压缩。阈值是 min(窗口 × 0.8, 窗口 − 单步输出上限 − 摘要预算)，默认的 256K 窗口是 209,715（128K 窗口是 98,304）。压缩分两步：
  1. 先裁剪旧的工具输出：超过 8,192 字符的只留开头 4,096 和结尾 1,024 字符。
  2. 还不够，就让模型把较早的对话写成一份结构化摘要（要求、文件、错误、正在做的事……），最近一段原样保留（窗口的 16%，最多 32K：256K 窗口是 32K，128K 窗口约 18K），然后接着做当前任务。
  终端会用 ⟲ 提示。代价：
  - **写摘要的请求不用重读对话。** 这个请求重复了被压缩的那段对话。服务端在每次生成结束时都存了一个快照（最近 48 个，每个 5 MiB），所以它从这段对话里最后一次生成结束的地方接着算，只读入后面那一点：通常是一条工具结果和摘要指令。2026-11-29 之前要把整段重读，128K 窗口下约 8 万 token，十分钟左右。
  - **生成摘要：** 结构化摘要连同思考约 700–2,500 token，按 8–9 tok/s 要 1.5–5 分钟。
  - **之后的一步：** 重新读入摘要和保留的原文。256K 窗口保留 32K，约 4–5 分钟；128K 窗口保留约 18K，2–3 分钟。

  一次压缩合计：256K 窗口约 7–10 分钟（估算），上下文涨到约 210K 才发生一次；128K 窗口约 5–8 分钟，每到约 98K 一次。同样多的工作，256K 窗口的压缩次数不到 128K 的一半。`dsv41 test --only compact`（16K 小窗口，每轮读一个文件）实测：
  - 摘要请求共 5,666 token，复用了 5,266，只读入 400；
  - 摘要 2,523 token；
  - 之后一步读入 4.7K token 用了 57 秒；
  - 最后的回答仍然答出了已经压进摘要的那个文件里的暗号。
- **单步输出上限。** 每一步的思考、回答和工具调用合计最多 16,384 token（`DSV41_MAX_TOKENS`）。写到上限时，截断处之后的内容会丢掉；如果当时正在写工具调用（比如用一条命令写一个大文件），这次调用不会执行。系统提示要求模型把超过约 300 行的文件分几次写；万一还是被截断，终端会说明，并在你的下一条消息里告诉模型。
- **调整。** `DSV41_CONTEXT` 改窗口，`DSV41_MAX_TOKENS` 改单步上限，`DSV41_COMPACT_HEADROOM` 改摘要预算（默认是窗口的 1/8，也是摘要的长度上限）。终端启动时会显示当前窗口和压缩阈值。
- **更大的窗口。** 不同窗口下的压缩阈值（单步输出 16K）：

  | `DSV41_CONTEXT` | 超过多少 token 压缩 | 原样保留 |
  |---|---|---|
  | 131072 | 98,304 | 约 18K |
  | 262144（默认） | 209,715 | 32K |
  | 524288 | 419,430 | 32K |
  | 1048576 | 838,860 | 32K |

  保留部分封顶 32K，是因为它在压缩后要重新读入：按 16% 算，1M 窗口要保留 16.5 万 token，每次压缩后重读约 20 分钟。
  成本实测（`mac-deploy-tests/mk/bench_long_context.py`，专家缓存 8 GiB）：
  - KV 状态 1M 时 3.1 GiB，读入时内存峰值比短上下文多约 5.5 GiB；
  - 解码在 128K 到 1M 之间都是约 6.6 tok/s（4K 时 7.7）；
  - agent 的一步（新增 2K token）从 26 秒变成 1M 时的 46 秒。
  
  真正的代价是冷读入，受 GPU 算力限制。读入按 4K token 一块，每块约 30 秒；上下文每多 10 万 token，每块再多约 3.6 秒。按这个算，250K、500K、1M 的冷读入是 35 分钟、79 分钟、3 小时 15 分钟，和下面的实测相差不到 1%。所以大窗口要靠下面的“会话状态存盘”，避免重读。

  2026-12-01 起，长上下文下随上下文增长的那部分开销大幅减少，这部分在 indexer（为每个 token 从全部上下文里挑出要看的 512 个位置）。新实现（`DEEPINFER_FAST_INDEXER`，默认开，设 0 退回原实现）选出的位置和原实现逐位相同：
  - **top-k：** 改成按 bf16 分数做基数选择的 Metal kernel，原来是 64 位键的 argpartition。
  - **候选块：** 第 20 层的候选块只给后面各层要用的行算，存成块下标，原来是 `[行数, T]` 的掩码。
  - **候选块内打分：** 第 24–36 层只对候选块打分，原来是全量打分后再掩码，现在和官方引擎一致。

  实测（真实的 99 万 token 会话状态）：
  - 读入一个 4K 块：79 → 55 秒（10 GB 专家缓存），其中 indexer 43 → 18 秒；
  - 通过服务端接着这段会话走一步（新增 8.2K token）：读入 110 秒，之前同样位置约 154–165 秒；
  - 生成 8.3 tok/s，之前 7.1。

  同一天又做了三项（同样不改结果）：
  - **8K 读入块：** 读入块从 4K 改成 8K（`DEEPINFER_PREFILL_CHUNK`），每次读进来的专家摊到两倍的行上。末尾不超过 1/8 块的剩余并进最后一块，agent 一步新增 8.2K token 只读一次，不再单独读一个 140 token 的小块。
  - **长窗口限制专家缓存：** 窗口超过 256K 时，`dsv41` 启动服务会把专家缓存限制在 10 GB（`DSV41_LONG_CACHE_GB`）。服务已在运行、缓存更大时，会提示 `dsv41 restart --cache-gb 10`。
  - **indexer 重排：** 每次 64 行、按 key 分片打分，按头求和的 kernel 每个线程处理 4 个 key。
  - **prefill 注意力：** 窗口和压缩 key 按下标直接读进 8×8 矩阵乘（`DEEPINFER_FUSED_PREFILL_ATTN`），不再先 gather 成 `[行, key, 512]` 再转 fp32；结果逐位相同（真实状态上 1,382 个查询块比对），注意力时间 −14%（每 8K 约省 5 秒）。

  实测：
  - **100 万上下文、新增 8K token：** 默认配置（16 GB、4K 块）107.8 秒，16 GB 加 8K 块 99.4 秒，10 GB 加 8K 块 90.0 秒（峰值内存 38.4 → 31.8 GB）。
  - **通过服务端接着 99 万 token 的会话走一步（长窗口配置）：**
    - 读入 8.2K token 95.5 秒，之前 110 秒，最早 154–165 秒；
    - 生成 7.4 tok/s，16 GB 时是 8.3。缓存小了，生成慢约 10%，但整步仍更快，内存也宽裕。
  - **短上下文（16K 提示，16 GB）：** 8K 块约 162 tok/s，4K 块约 151 tok/s；读盘 442 → 250 GB，MLX 峰值多 3.4 GB。

  上面的冷读入公式和下面的多轮表都是这些改动之前测的。

  质量检查（`mac-deploy-tests/long_context_check.py --dirs …,../DeepInfer`，2026-11-30，fast，专家缓存 16 GB，1M 那次是 10 GB）：在真实源码组成的长提示里不同深度埋入事实，再问模型。

  | 提示 | 埋入的事实 | 结果 | 冷读入 | 同一会话下一轮 | 生成 |
  |---|---|---|---|---|---|
  | 107K | 5 处，最远 85K | 全部找回 | 804 秒（133 tok/s） | 12 秒 | 8–9 tok/s |
  | 250K | 6 处，最远 240K | 全部找回 | 35 分钟（120 tok/s） | 13 秒 | 8.6 tok/s |
  | 500K | 6 处，最远 480K | 全部找回 | 79 分钟（105 tok/s） | 15 秒 | 8.7 tok/s |
  | 1M（997,875） | 6 处，最远 957K | 全部找回 | 3 小时 15 分钟（85 tok/s） | 15–16 秒 | 5.4–7.2 tok/s |

  反向查找每次都答对。末尾源码题要求说出最后一个文件里定义的一个函数或类：
  - 107K、250K、500K 都答对；
  - 1M 答成了 `_UserBufferManager`，这个类是那个文件导入的、每个函数签名里都有，但不是它定义的，所以检查判为 FAIL；
  - 接着追问，让它列出这个文件定义的函数和类，7 个定义和 5 个导入全部列对；重启服务后再问一个约 50 万 token 深处的文件，说出的 3 个函数也都对。

  多轮增长检查（`mac-deploy-tests/multiturn_context_check.py`，2026-11-30 至 12-01，fast，续跑后专家缓存 15 GB）：上面是一次读入整段长提示；agent 会话里上下文是一轮轮涨上去的，这个检查模拟的是后者。
  - **做法：** 声明工具、打开思考（low），历史里保留每一步的思考。和 dsh 的 agent 会话一样，每个请求都是上一个的延续。模型每步调用 `read_next` 拿到约 8K token 源码，写一句概括，再接着调用；上下文每涨 12.5 万 token，停下来提问一次。
  - **质量：** 135 个请求、119 批，涨到 993,462 token。
    - 119 句概括都点到了该批的文件或函数，没有循环或截断，也没有一次需要催它调用工具；
    - 8 次提问全对：到当时为止见过的事实（1/1 到 8/8）、第一批的第一个文件；最后一次还问了约 48 万 token 处一个文件定义的函数，也答对了。
  - **缓存：** 每步只读入新的那一批，缓存一次都没有失效。跑到 176K 时停了一天（机器要用），第二天重启服务后续跑：18.5 万 token 的状态从 SSD 载入，这一步 3.8 秒出首字。
  - **时间：** 请求合计 4.5 小时，其中读入 3.9 小时、生成 0.6 小时。到 128K 用了 27 分钟，256K 用了 56 分钟，512K 用了 2 小时。

  | 上下文 | 读入一批（约 8K token） | 生成 | 一步 |
  |---|---|---|---|
  | 0–125K | 81 秒 | 8.5 tok/s | 96 秒 |
  | 375K–500K | 112 秒 | 7.8 tok/s | 128 秒 |
  | 875K–1M | 154 秒 | 7.1 tok/s | 167 秒 |

  - 分批读入按 token 算比一次性冷读入慢约 20%：一次性读 1M 是 3 小时 15 分钟，这里读入合计 3.9 小时。
  - 服务端内存占用从 26.7 GB 涨到 32.3 GB，swap 6–15 GB。
  - 攒到 1M 就要读 1M token 的内容，在这台机器上总要几个小时，和分几步读关系不大。使用时感受到的是每一步的等待：上表里从约 1.5 分钟涨到约 2.8 分钟。

  打开大窗口的方法：
  - 终端：`dsv41 --context 1048576`，或 `DSV41_CONTEXT=1048576 dsv41`；
  - Web：`DSV41_CONTEXT=1048576 dsv41 web`。

  窗口超过 256K 时，由 `dsv41` 启动的服务专家缓存最多 10 GB。如果服务已经以更大的缓存在运行，会提示用 `dsv41 restart --cache-gb 10` 切换。

  已验证到 1M（一次性长提示、多轮增长两种方式）。默认是 256K（2026-12-01 起）：
  - 多轮检查里每步新增 8K token，125K 以下约 96 秒，125K–250K 约 105 秒，只慢约 10%；压缩次数不到 128K 窗口的一半。
  - 更大的窗口每步更慢（1M 时新增 8K 约 125 秒，indexer 加速前约 167 秒）；状态丢了要重读几个小时。所以 1M 只建议用在过夜任务和“读一次、问多次”上。
  - 回到 128K：`dsv41 --context 131072`。
- **会话状态存盘（SSD）。** 服务端把会话状态存在 `~/Models/dsh/kvcache-1214`（`DSV41_KV_DIR`）：
  - **什么时候存：** 另一段对话替换当前会话时、压缩把很长一段尾巴倒回去之前、服务退出时。
  - **怎么恢复：** 新请求在内存里对不上，就在磁盘上找最长匹配的状态载入，只读入新增的部分。
  - **存储：** 状态很小（每 token 约 3.2 KB，1M 约 3.1 GiB），最多存 20 GB（`DSV41_KV_GB`），按最近使用淘汰。
  - **开关和查看：** `DSV41_KV_CACHE=0` 关闭；`dsv41 status` 显示占用。
  - **实测（2 万 token 的对话）：**
    - 切到另一段对话时存盘用了 0.14 秒；
    - 切回来时载入用了 0.04 秒，这一步只读入新追问（5 秒，冷读入要 148 秒）；
    - 重启服务后接着问，载入 0.02 秒，这一步 8 秒。
  - **实测（上面 1M 检查的对话，998,177 token）：**
    - 服务退出时存盘 3.0 GB，重启全程 12 秒；
    - 重启后接着问，整个状态从磁盘载入，这一步 26 秒；状态在内存里时是 15–16 秒，从零重读要 3 小时 15 分钟。
- **2026-11-29 之前的版本没有压缩。** dsh 压缩插件的摘要预算默认是 65,536 token（按云端 1M 窗口设的），放在 64K 的本地窗口里算出来的阈值是负数，插件只记一条警告就不再压缩，会话会一直长过窗口。

## 速度预期（M4 Pro 48 GB，默认 `--fast` 模式，专家缓存 8 GB）

| 场景 | 实测（`dsv41 test`，2026-11-24；新会话与带图为 2026-11-27） |
|---|---|
| 新会话第一轮（约 1,500 token 提示） | 服务启动后的前两个新会话首字约 27–37 s（第二个顺带保存 system 提示和工具定义的状态）；之后的新会话直接复用这段前缀，首字 11–13 s（原来约 30 s） |
| 同一会话后续轮次 | 提示里 95% 以上命中前缀缓存，首字 4–10 s |
| 生成 | 约 8–10 tok/s |
| 一次带 bash 的问答（出命令 → 执行 → 读结果再回答） | 约 25–45 s |
| 带图片的请求 | 复用 system 提示和工具定义，首字约 20–23 s（原来约 33 s）；但不复用会话里之前的内容，会话里有图之后每一步都要从用户消息开始重算。看完图建议 `/new` 开新会话 |

`--lossless` 模式输出确定、可复现，但只有约 4.5 tok/s。服务端模式在 `dsv41 serve --lossless` / `dsv41 restart --fast` 时切换。

## 配置了什么

| 位置 | 作用 |
|---|---|
| `~/Models/dsh/venv` | 从官方标签构建的 Python SDK、官方 npm CLI `@deepseek-ai/dsh@0.3.0-rc.2` 及私有 Node 24.24.0（macOS arm64） |
| `~/Models/dsh/repl_history` | 交互输入历史，沿用 macOS libedit 格式，最多 2,000 条。多行草稿发送后记为一条，取消的草稿和审批答复不入历史 |
| `~/Models/dsh/home` | 终端 agent 的 `DSH_HOME`：会话（`sessions/<目录>/session-*/`）、附件、profile |
| `~/Models/dsh/home-web` | `dsv41 web` 的 `DSH_HOME`。必须和终端分开：Web profile 用 zstd 存会话，遇到终端的 `.jsonl` 会话目录会启动失败 |
| `~/Models/dsh/run` | 模型服务的 pid、模式、日志（`server.log`） |
| `~/Models/dsh/kvcache-1214` | 会话状态（KV）存盘，按模型配置和解码模式分目录，最多 20 GB。独立于 1017 缓存，旧会话仍可从历史记录重新编码 |
| `~/Models/dsh/tools-venv` | 联网工具（`dsv41_tools.py` 的 MCP 服务：搜索、浏览器；`mcp`、`playwright` 版本按 `constraints-tools.txt` 锁定） |
| `~/Models/dsh/browser-profile` | 浏览器工具的专用 Chrome 配置（登录状态保存在这里；删掉这个目录就等于全部退出登录） |
| `patches/sdk-minimal.local.yml` | 终端 agent 用的 overlay，见下 |
| `patches/web.local.yml` | `dsv41 web` 用的 overlay，见下 |
| `~/.local/bin/dsv41` | 指向本目录 `dsv41` 的软链接 |

`patches/sdk-minimal.local.yml` 在官方 `sdk-minimal` 之上改了这些：
- **本地端点。** 上下文窗口默认按 256K 规划（`DSV41_CONTEXT`）；服务端上限是 1M。冷读入约 85–135 tok/s，读满 256K 要半个多小时（250K 实测 35 分钟），但同一会话里每一步只读新增的部分。
- **默认推理强度。** 适配器的 `reasoningEffort` 跟随会话的强度（`DSV41_EFFORT`），没写强度的请求（上下文压缩）也用它。
- **上下文压缩。** 给 `compaction-basic` 配上适合本地窗口的摘要预算（窗口的 1/8），加上旧工具输出的裁剪（`tool-result-pruner`），见上面“长任务”一节。
- **输出上限。** 每步 16K token；人设后面加了一条规则：大文件分几次写，因为被上限截断的工具调用不会执行。
- **不断流。** 不设 5 分钟空闲超时，长时间 prefill 期间服务端没有输出，不应被当成断流。
- **关掉上传扩展。** 官方默认每个请求都附带整段会话日志（最多 8 MiB）和插件清单，本地服务用不到，所以关掉。
- **沙箱。** 官方 `sdk-minimal` 不加限制地执行 bash（它面向一次性容器）；这里改成 `workspace-write`。
- **审批。** 需要越权的操作会在终端里问 y/N。
- **联网。** 加上 dsh 自带的 `web_fetch`（只开抓取，走本地 HTTP 后端：dsh 内置的搜索后端都是 DeepSeek 云端 API）；用 dsh 的 MCP 客户端挂两个本地服务：`web`（搜索）和 `browser`（可登录的专用 Chrome，`DSV41_BROWSER=0` 时不挂）。
- **去掉 MCP 资源工具。** MCP 客户端会顺带加 3 个资源工具，这两个服务没有资源，所以关掉，省约 300 token。

`patches/web.local.yml` 改了这些：
- **端点和上下文。** 与上面相同的本地端点、上下文和默认推理强度（`dsv41 web --effort`）设置。
- **Minimal agent。** 整段重写了这个预设，只改两处：压缩插件的摘要预算、人设里的分段写文件规则（与终端相同）。旧工具输出的裁剪用 Web 配置本来就有的那个。
- **默认 agent。** 新会话默认用 Minimal agent；Standard、PTC 仍可在界面里选，但提示要大得多。
- **不额外请求标题。** 关掉 LLM 生成会话标题，它会多发一个请求，挤掉服务端唯一的前缀缓存。
- **遥测。** `DISABLED`。官方默认在你点评分或反馈时，会把会话前缀上传到 `dsh-otel-collector.deepseeksvc.com`。
- **上传扩展。** 同样关掉。

服务端（`deepinfer_mac/server.py`）只加了一个只读的 `GET /live` 接口，返回当前请求的阶段、prompt/缓存命中/已生成 token 数和已生成的文字。原因是官方 SDK 只在每一步结束时才给出完整消息，终端靠它做逐字显示。

## 手动安装 / 重装 harness 部分

已有 1214 环境更新代码后，可以单独补齐终端编辑器依赖并运行离线测试。测试使用临时目录、伪终端和独立的 macOS 命名剪贴板，不会覆盖系统剪贴板，无需启动模型。

```sh
cd ~/Models/DeepInfer-Mac
uv pip install --python ../dsh/venv/bin/python -c harness/constraints-dsh.txt prompt-toolkit wcwidth
../dsh/venv/bin/python -m unittest discover -s harness -p 'test_dsv41_*.py' -v
```

`install.sh` 做的就是下面这些（引擎和模型已经就位时）：

```sh
cd ~/Models && mkdir -p dsh
bash DeepInfer-Mac/harness/install_dsh.sh "$PWD/dsh/venv"
ln -sfn ~/Models/DeepInfer-Mac/harness/dsv41 ~/.local/bin/dsv41
dsv41 test
```

1214 本机使用 [dsh-v0.3.0-rc.2](https://github.com/deepseek-ai/deepseek-harness/releases/tag/dsh-v0.3.0-rc.2)。截至 2026-12-15，PyPI 未提供这版 SDK 和 runtime-bin 的配套 wheel。`install_dsh.sh` 从[对应提交](https://github.com/deepseek-ai/deepseek-harness/tree/3c8592f5417a5cb74e52832ac656260f3a3b58ee/python)读取 Python 源码，保留原版 RPC 客户端，将启动器默认入口指向同版本的 [npm CLI](https://www.npmjs.com/package/@deepseek-ai/dsh/v/0.3.0-rc.2)，本地包版本标为 `0.3.0rc2+local.npm`。Node 只安装在虚拟环境内。脚本用临时目录校验两个 profile，成功后替换虚拟环境，原环境旁存于 `venv.before-<时间>`。会话、浏览器配置、登录状态和用户设置独立保存。

Web 配置保留上游 Computer Use 插件的默认开关，安装脚本不会主动启用插件或授予 macOS 权限。这套安装覆盖本地聊天和 Web UI。需要上游独立二进制的可选 Office 下载与渲染功能不在此次验证范围内。

DeepSeek Harness 还处在开发者预览阶段（官方说明会有不兼容变更，也没有做过安全审计），所以这里固定了版本。升级前先在临时 `DSH_HOME` 里跑一遍 `dsv41 test`。

## 已知限制

- **单请求。** 服务端一次只处理一个请求，内存里只保留一份会话缓存（另外最多保留两段共享的 system 前缀）。同时开两个 `dsv41`，或者终端和 Web 一起用，会互相排队。被挤掉的会话会存到 SSD，切回来时载入（几秒），不用重读。
- **带图对话只复用 system 前缀。** 见上面的速度表。
- **长任务会被压缩。** 会话超过约 210K token（256K 窗口）后，较早的内容只剩摘要（agent 需要细节时得重新读文件）；每次压缩估计约 7–10 分钟，主要是生成摘要和之后重新读入保留的 32K 原文。单步输出上限 16K token，被截断的工具调用不会执行。
- **崩溃会丢掉内存里的会话。** 会话状态只在被别的对话替换、被倒回和服务正常退出（`dsv41 stop|restart`）时存盘。服务崩溃或断电后，长会话要从头重读：256K 约半小时，1M 要 3 个多小时。
- **长任务期间别让 Mac 睡眠。** 合盖或睡眠时生成会停住（2026-11-28 那次长任务因此拖了 19 个小时），接电源并保持开盖。
- **不能取消正在 prefill 的请求。** `Ctrl+C` 只能断开 harness，服务端要等这一步算完。
- **`working_directory` 工具。** 它能把 agent 的当前目录切到工作区外，但写入仍然被沙箱拦在启动目录里（已测）。

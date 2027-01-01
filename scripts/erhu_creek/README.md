# 溪桥暮归 · Reproduce the Creek erhu session

[English quick start](#english-quick-start) · [拟合与测量 / Fit notes](CALIBRATION.md) · [音轨配置 / Take matrix](takes.json) · [校验值 / Reference hashes](references.json)

这首原创练习曲长 85.513 秒。试听版使用每秒 1,000 组弓速、弓压、触弦位置、指位、张力和止音数据。普通 MIDI 播放会丢掉其中一部分。下面的命令会从曲谱生成动作，再调用 Rust 的 `Erhu::process_motion`。独奏不读钢琴或真人音频。

## 先复现一个版本

在包含这份说明的 **完整 Git 克隆** 根目录运行。需要 Git、Python 3.12 和支持 Rust 2024 的稳定版 Cargo。首次安装 Python 包、编译 Rust 依赖时需要联网。建议使用新的 Python 虚拟环境。Windows PowerShell 可以直接使用虚拟环境中的 Python。

```powershell
py -3.12 -m venv .venv-creek
.\.venv-creek\Scripts\python.exe -m pip install -r scripts/erhu_creek/requirements.txt
.\.venv-creek\Scripts\python.exe scripts/erhu_creek/render.py
```

默认生成 **V6.2 长弓柔和版**。打开 `target/erhu-creek/reference-long-soft/index.html`，或直接听同目录的 `Creek-V6.2-LongBow-Soft.wav`。严格核对时加 `--strict`。以下 `python` 均指装好依赖的解释器。已有文件不会被覆盖，请换一个空的 `--out` 目录或用 `--verify` 复核。

```sh
python scripts/erhu_creek/render.py --take v61 v62 legato long-soft midi --jobs 2 --out target/creek-compare
python scripts/erhu_creek/render.py --verify --out target/creek-compare
```

打开 `target/creek-compare/index.html`，按数字键同秒切换。29 秒听快弓，41 秒听换弦后的余音，54 秒听高把位，71 秒听长揉弦。勾选循环时从当前位置循环 8 秒。页面引用同目录 WAV，移动时保留整个文件夹。

如果要把试听发给别人，可以把刚刚渲染好的版本打包成**一个离线 HTML 文件**。下面这条命令会生成 `target/Creek-Listen.html`。收听时只需支持 FLAC 的浏览器。播放、下载与校验记录都在本页，不依赖同目录的音频。

```sh
python scripts/erhu_creek/portable.py target/creek-compare --out target/Creek-Listen.html
```

### 试听版本

| `--take` | 原试听文件 | 区别 |
|---|---|---|
| `v61` | Creek-V6.1.wav | 琴码和收弓版，V6.1 试听页的独奏 |
| `v62` | Creek-V6.2.wav | 双弦共用止弦位置，保留原换指 |
| `legato` | Creek-V6.2-Legato.wav | 103 处同弓换指衔接 |
| `soft` | Creek-V6.2-Soft.wav | 连弓版改用较柔和的辐射参数 |
| `long` | Creek-V6.2-LongBow.wav | 改变 26 个长音的右手动作 |
| `long-soft` | Creek-V6.2-LongBow-Soft.wav | 长弓配合柔和辐射，默认选项 |
| `duo` | Creek-V6.2-Duo.wav | 连弓版和单独合成的 211 音钢琴声部 |
| `v61-duo` | Creek-V6.1-Duo.wav | V6.1 和相同钢琴声部 |
| `midi` | Creek-MIDI-2c69f10.wav | 当时的上游 MIDI 路径，同谱，使用旧核心及其原预设 |

独奏名后加 `-dry` 可以关掉房间声。`fixed` 固定筒壁，`rigid-finger` 固定指端，`separate` 取消双弦共用指位，`front` 和 `far` 切换拾音位置。`--list` 列出所有文件。`--take all --jobs 2` 生成 33 份 WAV，含 V6、钢琴、合奏及实验对照。其中两份故意使用同一套动作和参数，作为复核基准。完整重建建议预留 4 GB 空间和数十分钟。`--mp3` 额外调用带 libmp3lame 的 FFmpeg 输出 320 kb/s 文件。

## 琴筒和后窗怎么听

下面两条命令互相独立。第一条生成五份长弓整曲干声。第二条从头计算单弓、分路声压和裸筒敲击。每条命令结束后，打开终端提示的 `index.html`。

```sh
python scripts/erhu_creek/render.py --take window-276 window-503 window-720 test-touch test-seat1 --jobs 2 --out target/creek-body
python scripts/erhu_creek/resonator.py --jobs 2
```

- 前三份分别采用 27.6%、约 50.34%、72% 的后窗面积比例。`window-503` 和 `long-dry` 逐样本相同。按 2 和 4 比较同样传声条件下的原琴和试验琴，按 4 和 5 比较试验琴的两种辐射设置。建议听第 49 秒和 77 秒。
- 拆听页从 E4 开始。先点「整琴」，再点「去后窗声」和「去木板声」。这两个按钮只静音声压分路，木板、琴皮和空气仍然相互作用。「木板放大试听」单独标注增益，放大信号不混入整琴。要固定筒壁再重算机械运动，用 `render.py --take legato-dry fixed`。
- `resonator.py --study parts` 只做拆听。`--study sweep` 可选音高、弓速和八档开度，保持原电平。`--study bare` 用两个声压峰拟合试验琴。每次另用空目录，见[试验方法和限制](CALIBRATION.md#soundbox)。

## 怎么判断差在哪一步

1. `python scripts/erhu_creek/render.py --motion-only --strict` 只生成乐谱和演奏数据。`performance/` 中有 3 份 MIDI、逐音表、弓序、换指表与六组待核对的动作。每份 `.f64` 为 85,514 行，末行用于插值。每行八个小端双精度数依次为弓速 m/s、有符号法向力 N、触弦点离码距离 m、内外弦有效弦长 m、内外弦张力 N、止音标志。正压选内弦，负压选外弦。大于 1.3% 的弦长跳变保留离散换指。
2. `raw/<take>.wav` 是 48 kHz、双声道、32 位浮点合成输出。每轨 4,104,624 帧。驱动逐毫秒检查能量收支和有限值。干声两声道相同。`report.json` 记录核心修订、包版本、时长、哈希和测量值。
3. `Creek-*.wav` 是 24 位 PCM。用 DeMan 表对整轨施加一次固定增益，独奏与合奏目标 −19.8 LUFS。钢琴独立调到 −25.5 LUFS，最后 360 ms 衰减。合奏混入的是单独导出的 24 位钢琴轨，二胡仍为浮点。没有对二胡成品做逐音均衡、门限或降噪。
4. 看到 `exact` 表示该轨原始文件和成品的 SHA-256 均匹配，合奏仅比成品。`levels close, hash differs` 表示哈希不同，17 个五秒片段、6 个频段和四倍采样峰值的最大差均不超过 0.5 dB。这个提示只能帮助定位差异。`different` 返回非零。严格模式还要求全部动作和 MIDI 哈希匹配。编码器不同可能令 MP3 字节不同，校验以 WAV 为准。

使用 `--mp3` 时，`report.json` 的 `mp3` 字段另记文件 SHA-256 和 `matches_reference`。原有的 22 份 MP3 在 Windows 的 FFmpeg 8.1.2、libmp3lame、320 kb/s 下逐字节匹配。没有旧 MP3 的实验轨返回 `null`。标签、封装和编码器版本都可能影响文件哈希。MP3 对比不参与 `--strict` 的 WAV 判定。

### 复核旧试听网页

原试听页内嵌 48 kHz、16 位 FLAC。二胡用增益调整后的浮点数据直接编码，左右相同的干声只存一个声道。钢琴从已导出的 24 位成品读取。原始浮点音轨和母带都要保留到打包完成。

```sh
python scripts/erhu_creek/render.py --take all --jobs 2
python scripts/erhu_creek/portable.py target/erhu-creek/reference-all --page v62 --strict --out target/Creek-62.html
```

`--page v60`、`v61`、`v62` 按旧页面的顺序选择本工程的 5、9、18 个条目，共 24 条不同的合成轨。[旧版标签与 FLAC 校验值](web_references.json)用于逐条比对。可改用 `--take long-soft long legato v61 midi` 自选顺序。若不指定范围，打包输入目录的全部音轨。单文件页没有嵌入外部演奏、旧项目音源或真人分弓。未出现在旧页面的版本标记为 `no archived FLAC`。此时 `--strict` 核对已有 WAV 参考值。编码器版本不同可能改变 FLAC 文件字节。

### 版本和常见问题

- `reference` 默认从本地 Git 历史读出 [e5c3ec3](https://github.com/Yikai-Liao/amphion/commit/e5c3ec350945d0fe10e6b0cc78337e006f7f58bb)，在 `target/erhu-creek/cache/` 隔离构建。原工作区和当前分支不变。`--engine checkout` 使用当前源码；主线后来改了房间耦合、弓弦摩擦和变调时的位移连续性，干湿轨都可能不同。此模式仍按历史 WAV 打分，`different` 会返回非零并保留渲染和报告。若在写出报告前提示 `invalid ledger`，则是动力学能量收支失败，不是参考差异。
- GitHub 的 Download ZIP 不含历史。请用 `git clone` 获取仓库。浅克隆先运行 `git fetch --unshallow origin`。只用源码包时可以试 `--engine checkout --take long-soft`。钢琴和历史 MIDI 对照始终需要对应的 Git 提交。
- 二胡使用随附的琴体参数与拾音参数。直接加载上游的 `erhu_calibrated.json` 时，旧值 `skin.sigma0_s_inv=135` 可能触发上限 120 的检查。此处保留原件，`midi` 对照明确使用最初能读取它的版本。复现独奏时不要手动替换参数或自行改上限。
- 参考环境为 Windows x64 GNU、Rust 1.101.0、Python 3.12.14。不同平台的数学库、浮点指令与优化器可能引入差异。先看 `report.json` 中的动作哈希，再对原始浮点 WAV、24 位 WAV 分步核对。`--offline` 要求本地 Git 对象和 Cargo 依赖都已缓存。
- 快速测试用 `python scripts/erhu_creek/test_session.py`。原始外部对照录音、其他音源、旧版试听网页及预编译程序不参与生成。本目录的试听页只播放本次合成的音轨。

## English quick start

Use a full clone, Python 3.12 and stable Rust with Cargo. Run these commands at the repository root. The first command after installing the dependencies renders the recommended soft long-bow solo from the original score. Use `--take v61` for the earlier bridge demo.

```sh
python3.12 -m venv .venv-creek
. .venv-creek/bin/activate
python -m pip install -r scripts/erhu_creek/requirements.txt
python scripts/erhu_creek/render.py
python scripts/erhu_creek/render.py --verify --out target/erhu-creek/reference-long-soft
```

Open `target/erhu-creek/reference-long-soft/index.html`. To compare the MIDI-only baseline with three expressive performances at matched loudness, run the following command and open `target/compare/index.html`.

```sh
python scripts/erhu_creek/render.py --take long-soft legato v61 midi --out target/compare --jobs 2
python scripts/erhu_creek/portable.py target/compare --out target/Creek-Listen.html
```

The optional second command creates a standalone HTML player with embedded 16-bit FLAC, downloadable tracks and a local verification report. Keep the raw and PCM24 files until packing finishes. On an all-takes render, `portable.py target/erhu-creek/reference-all --page v62 --strict` checks the 18 modeled entries from the historical V6.2 listening page. The layouts are new. External performances and comparison recordings are excluded.

Only the MIDI baseline uses the old stock preset. The session rebuilds the score, 1 kHz motion, body, observer, receiver geometry, bow and room settings before rendering. `--engine checkout` uses your local erhu code instead of the historical render engine. A `different` verdict still returns a nonzero exit status and preserves the completed comparison: both dry and wet takes can change with the model. The piano and MIDI baseline always use their recorded revisions. All builds are isolated and leave the working tree intact. For `--take all` allow several GB and tens of minutes. FFmpeg is optional for `--mp3`.

For the five dry soundbox takes use `--take window-276 window-503 window-720 test-touch test-seat1`. The middle opening is a deliberate copy of the `long-dry` configuration. The two trial takes use a separate soundbox fitted to two pressure peaks. Run `python scripts/erhu_creek/resonator.py` for the independent receiver paths, eight opening fractions and bare-body impulse tests. Open `target/erhu-creek/resonator-all/index.html`. Use the whole, skin, wall and rear paths at their recorded levels. The wall monitor has extra gain for listening only.

Check `report.json` for the first mismatch. `--strict` requires exact reference MIDI, motion, float WAV and PCM24 hashes. A level comparison alone cannot establish identical timbre. Cross-platform numerical differences can affect the SHA-256 values. Run `python scripts/erhu_creek/test_session.py` for fast tests without synthesis. The optional [fit tools](CALIBRATION.md) are independent of playback.

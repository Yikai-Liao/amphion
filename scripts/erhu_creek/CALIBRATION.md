# Creek 录音配置与拟合记录 / Calibration

本目录记录《溪桥暮归》独立试听的制作方法。`inputs/` 放最终使用的参数和汇总测量，`calibration/` 放搜索范围、标注、测量值与历史损失。所有实验把新结果写到独立目录。它们不会覆盖试听参数、修改官方校准文件或给基准成绩背书。

## 可以复查什么

先按 [README](README.md) 安装依赖。在仓库根目录运行下列命令，任选一条。每次使用空目录，或通过 `--out` 指定新位置。

| 命令 | 内容 |
|---|---|
| `python scripts/erhu_creek/fit.py check` | 从弓段统计重算四种长音轮廓，核对音垫，复算旧琴体记录，渲染当前琴体校准音与 36 次拨弦 |
| `python scripts/erhu_creek/fit.py finger --jobs 2` | 在上一版琴体上重做 75 组指端参数搜索，每组四个音、三个拨弦位置 |
| `python scripts/erhu_creek/fit.py body --jobs 2` | 19 个变量，38 代，每代 12 次完整的九音物理仿真。可用 `--generations 1` 检查环境 |
| `python scripts/erhu_creek/fit.py radiation` | 重算三套辐射参数，用有限差分检查梯度，再用独立的 Rust 正向计算核对压力。临时文件需要约 1 GB |
| `python scripts/erhu_creek/fit.py legacy --generations 1` | 在已提交的求解器上检查早期琴体目标和搜索路径。省略代数时运行 36 代 |

默认输出位于 `target/erhu-creek/fit-<step>/`。搜索使用固定初值和种子。单独重做一个阶段时，其他阶段固定使用原工程参数，以便定位差异。完整渲染不需要跑拟合。

## 从曲谱到声压

- `score.py` 记录每小节的音高、时值、弓组、速度和滑揉指示。`phrasing.py` 在实际时间轴上输出 MIDI、分弓与表情。`accompaniment.py` 在同一速度图上编写钢琴声部。`parts.py` 同时输出原生 MIDI 接口的事件流和钢琴音符、踏板事件。
- `motion.py` 在 25–710 mm 的可用行弓范围内，用约束最小二乘求 62 弓的端点。`wrist` 是早期动作，`ending2` 加入按弦类别相关的收弓。`common62` 让两弦共享按指位置，弓毛决定发声的弦。`separate62` 对照只改按弦。`silk1` 调整同弓指位交接。`swell1` 用四类轮廓在保留弓向、行程和左手数据的前提下调整长音。
- [takes.json](takes.json) 给出每条轨道的配方。`foot` 为琴码底半径、高、底厚，单位 m。`felt` 为宽、长、距码间隙、密度与等效弹性模量，单位 m、m、m、kg/m³、Pa。`stop` 为指端等效质量、阻力与刚度，单位 kg、N·s/m、N/m。`receiver` 依次为方位角（度）、水平距离（m）与高度（m）。`hair` 为弓毛根数及模型松香深度参数。房间量固定为 0.45，干声为 0。
- `src/bin/perform.rs` 将 1 kHz 动作插值为 48 kHz 控制帧。琴体和拾音配置在生成第一帧之前读入。`master.py` 负责独立的响度处理和测量。即使波形完全一致，也不能据此认定与真人演奏同等真实。

## 参数从哪里来

**音垫、琴码与指腹**　音垫几何来自安装画面的量级估计，材料为等效参数。`calibration/pad.json` 保存 29 个候选的孤立音结果。最终选择 9 号有接触和耗散的音垫，未按单音损失全局最低选取。琴码用 7 mm 底半径、8.5 mm 高和 1.5 mm 底厚。指腹搜索用三处 0.12 mJ 虚拟拨弦，对稳定分音的衰减率作加权比较。选中 0.38 g、4.95 N·s/m、640 N/m。在最终琴体上，从固定指端改为该接触，停止弦衰减的加权误差从 28.596 降至 3.812 s⁻¹。这个数值含参与开发的音，无法代表独立盲测。

**琴体**　`calibration/cloud.json` 定义每个变量的名字、上下限与对数标记。九个音为 MIDI 62、64、66、67、69、71、74、76、78。每音两个弓速区间，比较相对分音、分频段能量、音准、音量、谱质心和倍频异常。以 `inputs/box3.json` 为初值，固定上一版 `seat1` 观察器，安装所选音垫后搜索。种子 741026，初始标准差 0.113。在原 Windows 环境重跑 456 个候选，最终目标值 3.148403189，24 个参数值全部匹配。部分值在搜索边界上，应当视为等效拟合结果。

**早期琴体的限制**　`box3` 在早期开发求解器上搜索，V6 和 V6.1 沿用保存值。`calibration/box3-measured.json` 的 18 组测量复算为 3.344203830。对同一组参数和相同训练动作，在后来提交的 `e5c3ec3` 上重新拉训练音得到 3.32656617。`legacy` 是跨版本复查，不能承诺每一代重走相同路径。复现已发布的音乐直接用保存值。V6 和 V6.1 的整曲有独立的 WAV 哈希。

**拾音**　`radiation_fit.py` 以两套九音动作为输入，记录 88 个膜模态速度与后窗流量，按实际传播延时计算声压。只对下游观察器的 17 个辐射系数求导，保留耦合动力学。`touch` 用双弦共同止弦、各自张力的训练动作。整曲中沿筒缘走弓的控制随后加入。`seat1` 和 `hall4` 用前一阶段的两组单音动作。重算的三个版本与保存系数的最大绝对差小于 1×10⁻¹⁰。`touch` 目标从 1.47718 降至 1.03150。这个拟合发生在辐射模型上，成品没有静态后置均衡。

<a id="soundbox"></a>

## 琴筒、音窗与分路声压

运行 `python scripts/erhu_creek/resonator.py --jobs 2`。默认结果在 `target/erhu-creek/resonator-all/`。首次建议预留 1 GB。加 `--strict` 要求单弓和开窗测试的控制及原始 WAV 哈希匹配，敲击反求的两个参数在记录精度下相同。对照值在 [resonator.json](calibration/resonator.json)。整曲渲染直接读取 [takes.json](takes.json) 中的 `body_variants`，保留原琴体的其他参数。试验结果不写回原件。

**单弓拆听**　`parts/` 内有主版的 D4、E4、G4、A4、D5、E5、G5，以及试验琴的 E4 和 E5。按练习样本的时长和动作类别制作单弓。每个音从同一次仿真记录 80 个琴皮模态速度、8 个木板模态速度和后窗流量。按原接收器系数、符号与传播延时计算三路声压。三路保留相位。合成前用双精度检查，声压之和与浮点输出之差的均方根在参考环境下低于原信号 151 dB。导出的分路文件另存为 32 位浮点 WAV。

取每弓 24% 至 62% 的中段，按均方值计算相对整琴的电平。E4 上木板直达声为 −33.93 dB，去掉这一路后整音变化 −0.03 dB。去掉后窗声后整音变化 −3.65 dB，第二次谐波变化 −11.51 dB。木板也通过边界和内腔改变琴皮运动，这些数字只描述麦克风收到的分路声压。放大文件 `wall-monitor.wav` 的增益写在 `paths.json`，不用于任何测量。

**音窗开度**　`sweep/` 中每档 12 个音、两种弓速，共 192 次分弓。每段 0.86 秒，取第 9600 至 30999 帧算均方根，起点为 0。参照[制琴工作室的钻孔记录](https://www.szzwch.com/newsinfo/2744168.html)设置开度。模型把镂空花窗近似成一个有效出口，开度指相对模型内孔的面积比。相对 72% 开度，27.6% 时慢弓 A4 增加 1.12 dB，A5 仅下降 0.02 dB。模型在高把位对开度不够敏感。整曲统一响度，检验原电平请听本组单弓。

**裸筒敲击**　`src/bin/knock.rs` 保持静态预张力，去掉琴弦、琴码、音垫和弓，以 1 μN·s 冲量激励原码脚位置。内部 96 kHz，记录 0.4 秒、48 kHz 的响应。比较十分之一冲量下的归一化响应。把前后声压相加，补零至 192000 点，在 350–560 Hz 与 725–1100 Hz 之间分别定位峰值。主版约为 460 和 979 Hz。固定木板、调整开口、用等径直筒替代出口的结果保存在 `bare/knock.json`。

参照[陈通、蔡秀兰和郑敏华的实验](https://www.jac.ac.cn/cn/article/pdf/preview/10.15949/j.cnki.0371-0025.1991.01.011.pdf#page=2)，试验琴以 462 和 900 Hz 为拟合目标。原实验中前者为耦合峰，后者来自膜的固有频率测量。用第二个声压峰近似后者有局限。试验参数为 3619.642127 N/m 与 0.600137。它们只用于 `test-touch` 和 `test-seat1`。双峰吻合无法证明整琴更接近真人演奏。

## 资料来源与使用范围

单音统计基于 Zehao Wang 和 Jingru Li 的 [Erhu Playing Technique Dataset v0.99](https://doi.org/10.5281/zenodo.4320991)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本工程提取了弱分弓的分频段与分音幅度、20 段相对动态、收弓时间，以及筛选后拨弦的衰减中位数。相关数据包括 `inputs/arc-dynamics.json`、`inputs/real-tail.json`、`calibration/detache.json`、`calibration/finger.json` 中的参考统计及派生轮廓。拆听的动作时长在 `calibration/resonator.json`，样本编号见 `motion.NAMES`。以上测量和转换由本工程完成。仓库不含对应录音。演奏与测试中存在调参时听过的音，结论只限于本次演示。

参考画面包括[蒙皮和换皮](https://www.bilibili.com/video/BV1zrH8zpE4D/)、[六面合筒](https://www.bilibili.com/video/BV1fS4y1B7mc/)、[琴码和音垫](https://www.bilibili.com/video/BV1d4411K7ci/)、[换弦](https://www.bilibili.com/video/BV19o4y1Q7by/)及[揉弦分解](https://www.bilibili.com/video/BV1xfsieiEEc/)。只据画面观察动作和结构，几何与接触值含估计。曲谱与伴奏为本工程原创。合成和拟合均不读取以上视频。

## English notes

Use `fit.py check` to repeat the bow-profile, pad, body and stopped-string checks. The optional `body`, `finger` and `radiation` commands run separate searches using the frozen parameters from the other stages. No fit writes back to the shipped inputs. The older `legacy` objective can drift on a newer solver as documented above. For audio reproduction use the frozen settings and [render.py](render.py).

The isolated-note descriptors and derived timing and decay statistics are adaptations of Zehao Wang and Jingru Li's [Erhu Playing Technique Dataset v0.99](https://doi.org/10.5281/zenodo.4320991) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No source recordings or external performances are included. The measurements document a development session. They do not establish blind listening results or independent benchmark acceptance.

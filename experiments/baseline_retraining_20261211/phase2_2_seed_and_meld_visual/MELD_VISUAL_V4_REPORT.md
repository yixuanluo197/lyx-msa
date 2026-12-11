# MELD Visual V4 实测报告

状态：**PENDING_HUMAN_REVIEW**。仅 Canonical Train/Validation，无 Test、无下游模型训练。

## 共同检测池与预冻结规则

七方案统一读取签名 V3 `final/cases/*/standard_tracks`，未纳入既有 `improved_tracks`，故本轮结论限于共同标准检测池，不评判改进前端带来的增益；既有 YuNet 检测、框、轨迹、SFace 及两个 ASD 分数固定；未重跑检测或 ASD。池 SHA-256：`eb05eb2f122285ad775f00c12b8a37a4c4ecb7b693e02d35978bcf970e54228f`。旧 V0 的原生 8 FPS 前端仅作历史参考，不能把不同前端产生的差异归因于融合。开发/确认 Dialogue 复用 V3 的固定 SHA 分组，所有新阈值在确认信号计算前冻结，未根据覆盖结果调参。

所有主方法都要求正向目标身份支持（目标相似度≥0.45、相对第二角色差≥0.12、无强冲突）；跨镜头身份余弦≥0.5。ASD 不是 Canonical Speaker 身份真值。独立 raw ASD 活跃轨迹接受率另见 ASD_IDENTITY_GUARD_DIAGNOSTIC.csv，明确列出原接受被滤除、原拒绝但新守卫接受、二者共同接受/拒绝四格计数；移除不兼容镜头后可恢复部分原先跨镜头拒绝的话语，因此新守卫总数不等于原数简单减过滤数；其身份过滤只是技术证据，不能当作已确认误匹配。

历史V0独立raw重建覆盖为Train4012/9989（40.16%）、Validation445/1109（40.13%）；旧下游official AND rebuilt共同mask仅2786/9989（27.89%）、421/1109（37.96%）。这两种口径不同，见HISTORICAL_MASK_REFERENCE.csv。本轮7候选使用独立重建质量mask，不因官方缓存为零排除；不将官方特征数值作为模型输入。

V0 固定池回放是 **代理回放**：旧逐身份帧分数与 landmark 对齐图像未被缓存，因此使用既有框的灰度64和缓存聚合身份分数，8 Hz 子采样运动≥1.4、同步相关≥0.15；不能宣称与原生 V0 完全一致。融合按同一目标轨迹上的身份和嘴动/同步或 ASD 证据接受，绝非逐话语接受布尔并集。完整方案额外要求 ASD 支持、MELD-FAIR-inspired within-clip CTC variant（现成HF32-symbol官方预训练权重，不是FAIR原torchaudio29-symbol checkpoint或完整FAIR复现）的实际 CTC 规范化保留词覆盖≥0.8且排除未展开数字文本（本地无num2words，不把删去数字后的覆盖当作完整原文覆盖）、轨迹中对齐语音支持≥0.2、静音排除及早段选择延迟/后段确认同步≥0.15。旧 V0 本来已有短 lag 搜索；V4 新增的是镜头/静音门控、连续时间戳和分时确认，而非首次支持 lag。有效参数分别是legacy proxy最少4对、新heldout同步最少8对；冻结POLICY里的minimum_sync_pairs=4仅对应旧proxy，新helper实际默认8在全部signals一致生效，未事后修改。

## 实际覆盖与保留

|Split|方案|实际可编码有效/总数|实际视觉覆盖率|较历史新增|历史失去|
|---|---|---:|---:|---:|---:|
|train|historical_v0_native_8fps|4012/9989|40.16%|0|0|
|train|v0_fixed_pool|3665/9989|36.69%|1157|1504|
|train|talknet|4708/9989|47.13%|1708|1012|
|train|light_asd|4608/9989|46.13%|1686|1090|
|train|v0_talknet|5639/9989|56.45%|2067|440|
|train|v0_light_asd|5621/9989|56.27%|2065|456|
|train|v0_both_asd|5304/9989|53.10%|1888|596|
|train|full_v4|964/9989|9.65%|304|3352|
|validation|historical_v0_native_8fps|445/1109|40.13%|0|0|
|validation|v0_fixed_pool|416/1109|37.51%|145|174|
|validation|talknet|551/1109|49.68%|214|108|
|validation|light_asd|548/1109|49.41%|208|105|
|validation|v0_talknet|655/1109|59.06%|257|47|
|validation|v0_light_asd|661/1109|59.60%|259|43|
|validation|v0_both_asd|622/1109|56.09%|238|61|
|validation|full_v4|117/1109|10.55%|39|367|

CTC 技术对齐可用：{'train': 5576, 'validation': 647}。共同池存在正向目标身份轨迹：{'train': 6710, 'validation': 784}。共同池有轨迹但角色无模板：{'train': 1655, 'validation': 152}。六角色既有冻结模板覆盖的协议条件上界为 {'train': 8306, 'validation': 953}，即 Train 8306/9989=83.15%、Validation 953/1109=85.93%；即使六角色每条全部可恢复，严格身份条件下也无法达到90%。缺少审核身份模板导致的覆盖上限是本协议条件上界，不能解释成目标实际不可见率；目标真实不可见、检测遗漏与身份验证失败必须由盲审区分。当前原始媒体确实缺失各1条，这是“现有源媒体条件下”无法提取的确定资源缺口；其余真实不可恢复数量不可估计，不能由拒绝原因直接推断。CONDITIONAL_RECOVERABILITY_BOUNDS.csv 分别列现有媒体、固定轨迹池、六角色模板和正向身份守卫的条件上界，任何一项都不等于目标说话人真实可见率。

## 各证据贡献与拒绝分母

VISUAL_ABLATION_COMPARISON.csv 明确列出各方法拒绝数、原V0保留率（以原接受为分母）、新技术接受率（以原拒绝为分母）；新增正确接受率与误接受率因独立人审分母0保持NOT_ESTIMABLE。EVIDENCE_CONTRIBUTION.csv按话语和轨迹分别记录身份、嘴动、同步、两个ASD、双模型一致、CTC与完整门控各级数量；不同单位不混用。HISTORICAL_FAILURE_RECOVERY.csv 从签名Canonical roster显式桥接source_utterance_index与published utterance_index（两者不保证相同），逐键核验媒体SHA和原valid后，对原V0逐类拒绝原因给出同分母实际恢复率；TRACK_SHOT_FAILURE_COUNTS.csv独立统计每条轨迹/镜头多种拒绝证据，原因可重叠且不可相加为话语拒绝总数；逐方法主拒绝原因仅为路由解释，最后镜头的原因不代表全部镜头。

同键配对的技术覆盖变化（不是准确率提升）如下，完整分母见PAIRED_VISUAL_DECISIONS.csv：

- train: v0_talknet相对v0_fixed_pool新增1975、失去1条，共同接受中214条选中轨迹集合不同。
- train: v0_light_asd相对v0_fixed_pool新增1956、失去0条，共同接受中198条选中轨迹集合不同。
- train: v0_both_asd相对v0_fixed_pool新增1639、失去0条，共同接受中167条选中轨迹集合不同。
- train: v0_talknet相对talknet新增931、失去0条，共同接受中99条选中轨迹集合不同。
- train: v0_light_asd相对light_asd新增1013、失去0条，共同接受中94条选中轨迹集合不同。
- train: full_v4相对v0_both_asd新增63、失去4403条，共同接受中66条选中轨迹集合不同。
- validation: v0_talknet相对v0_fixed_pool新增241、失去2条，共同接受中28条选中轨迹集合不同。
- validation: v0_light_asd相对v0_fixed_pool新增247、失去2条，共同接受中27条选中轨迹集合不同。
- validation: v0_both_asd相对v0_fixed_pool新增206、失去0条，共同接受中24条选中轨迹集合不同。
- validation: v0_talknet相对talknet新增106、失去2条，共同接受中12条选中轨迹集合不同。
- validation: v0_light_asd相对light_asd新增115、失去2条，共同接受中15条选中轨迹集合不同。
- validation: full_v4相对v0_both_asd新增8、失去513条，共同接受中13条选中轨迹集合不同。

## DenseFace 与来源

冻结342维 DenseFace 权重，不训练。新候选全部独立编码既有 observed bounding box 的64×64灰度裁剪，每轨至多32个实际observed帧、先帧均值再按实际参与编码帧数加权池化（超过32帧的轨迹权重截断为32，不是原轨总帧数或时长）。实际不可编码接受数为 0（跨方法计数）；逐方法真实帧数、范数、有限性和selector/导出mask核验见 VISUAL_FEATURE_ENCODING_AUDIT.csv。未回填 V0 旧向量；未把插值帧用于 DenseFace。因原 landmark 未保存，本轮框裁剪几何不同于历史 landmark 对齐，不能作为“同裁剪编码器一致性”实验。此限制必须在未来下游输入研究中单独验证。私有新特征、身份向量、视频、音频、裁剪与逐样本决定不上传。

## 人工审核和研究判断

真实新增审核模板数量为0，故未进行身份模板扩充。接受、拒绝的确认 Dialogue 分层盲审材料实际写入私有 blind_review，提供匿名原片实时音频、联系表真实时间锚点和固定池完整observed框时间线（不暴露方法/分数）；行政映射独立保存在包外；包含新增接受、原接受、身份歧义、音画未确认及无稳定轨迹，不挑选成功案例。先为全体候选固定唯一首个主stratum，再做跨层话语全局去重，每层同Dialogue最多一例；跨层不同话语仍可共享Dialogue，未来整体误差估计必须同时考虑分层抽样权重与Dialogue聚类，不能把相关话语视为独立样本。本轮实际抽样 120 个唯一话语，按split的唯一Dialogue数量 {'train': 59, 'validation': 46}；各层目标/实际/短缺见HUMAN_REVIEW_MANIFEST.csv。两位 reviewer 独立空白表尚未填写；身份匹配准确率、ASD匹配准确率、新增正确接受率、误接受率与其估计误差均不可估计。技术接受不等于正式正确。

本轮没有可靠达到90%覆盖的证据。Full强制CTC且无未展开数字资格本身已限制Train最多5504/9989=55.10%、Validation643/1109=57.98%，再叠身份/ASD/同步守卫只会更低；因此Full是保守质量对照，不是追求高覆盖的默认替代。低CTC置信度可能来自LibriSpeech到sitcom域差异、噪声/重叠、非逐字文本、极短片段或局部错位，不能据此宣称真实音画不同步或视觉不可恢复。将来可在盲审后研究CTC是否应作为可选证据，本轮不事后取消门控。更严格的身份与时间验证可能降低技术接受，这不是已证实质量下降。应优先审查 v0_both_asd 的新增/保留样本及 full_v4 的同步拒绝，验证保守确认门控是否过严；不得据未审核的覆盖率选择正式特征。人审完成前不具备宣称新视觉质量优于 V0 或直接进入正式 MELD 下游重训练的条件。建议保留 V0 历史输入，V4 作为候选独立保存，先做身份/同步盲审，再研究身份模板扩充和 landmark 可复现存储。

## 源码冻结与交付修复

初始11个V4源码/测试在 signals 启动前独立冻结，原Git HEAD尚不包含这些新增文件。随后compute缺媒体分支变量遮蔽被修复，并补全池/媒体/CTC签名复核、可编码mask核验和聚合报告；这些后处理修复以独立source manifest记录，未更改原signals、身份/同步helper或选择规则。PREENCODE、COMPUTE、ENCODE、REPORT的实际源码哈希分开保存。FROZEN_TO_DELIVERY_SOURCE.patch可从交付源码反向恢复原11文件；PREENCODE_TO_DELIVERY_SOURCE.patch和COMPUTE_TO_DELIVERY_SOURCE.patch分别恢复后续独立执行快照，FROZEN_SOURCE_RECOVERY.json记录反向SHA逐文件一致和再正向恢复交付字节的实际验证。请在隔离副本应用恢复patch，不修改正在运行的源目录。

## 可复现证据

代码：meld_visual_v4/run.py、fusion.py、review.py、alignment.py、identity.py、ctc_run.py。运行入口依次为 --stage freeze/signals/compute/encode/report。严格来源核验复用 V3 collect_records，覆盖四个完整 shard receipt、原始媒体/输入签名/每个特征 NPZ。来源 roster SHA-256：`6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09`。私有 receipts SHA：`{"CTC_FINAL_RECEIPT.json": "0eee9e00c628e5ab1d4110fd378243848a102126259bd28b4c936a2902fc6300", "DENSEFACE_RECEIPT.json": "55041d62e0112368d4e1078616be291c1f5eaa8d33316e2486baa52b2947d8b7", "FULL_SIGNAL_RECEIPT.json": "e3ddd0a865237510bd88342339ea9bfb2438fc9f2fa792cb4143a000e9119a69", "FUSION_RECEIPT.json": "66234a245470124fc3f8c078b094a9bb189d957352cd7bdee0771f20764df93d", "PILOT_SIGNAL_RECEIPT.json": "3b97c764ea67079e623ce13f8b0a2cc73f33b7cd9f4893dc3070158c72db884e", "PREENCODING_RECEIPT.json": "2e4e823647ca10aa65f6c557d98eadca0d5eaa68eabdd2a3ea4c99dc330ac8c9"}`。完整 SOURCE/POLICY/模型和池哈希保存在私有 LOCKED_PROTOCOL.json；公开 manifest 由总报告整合。

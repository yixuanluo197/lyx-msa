"""Render the V2 delivery reports from the independently accepted feature manifest."""
import argparse
import csv
from pathlib import Path

from store import ROLE, SPECS, read_json, sha256
from validate_release import READY

METHOD = {
    "IEMOCAP/text": "COSMIC 式 RoBERTa-Large 四层 BOS",
    "IEMOCAP/audio": "openSMILE 标准 IS10",
    "IEMOCAP/visual": "C100 面部与头肩上下文原生 Conv3D",
    "MELD/text": "COSMIC 式 RoBERTa-Large 四层 BOS",
    "MELD/audio": "IS13 ComParE、StandardScaler/L2、上下文 BiGRU",
    "MELD/visual": "FER+ DenseNet-BC100 k12 与冻结说话人匹配",
}
RUNTIME = "features_reconstructed_v2/full_generation"


def write(path, lines):
    with path.open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def dims(shape):
    return "×".join(str(size) for size in shape)


def create_matrix(output, manifest):
    fields = ("dataset","modality","frozen_at","method","utterance_shape","dtype","train_rows","train_valid",
              "validation_rows","validation_valid","test_rows","test_valid","repeat_bitwise_all_roles",
              "repeat_max_abs_error","status")
    with (output/"V2_SIX_PIPELINE_FINAL_MATRIX.csv").open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for dataset, modalities in SPECS.items():
            for modality, shape in modalities.items():
                lane = f"{dataset}/{modality}"
                records={role:manifest["shards"][f"{lane}/{role}"] for role in ROLE}
                writer.writerow({
                    "dataset":dataset,"modality":modality,"frozen_at":records["train"]["frozen_at"],"method":METHOD[lane],
                    "utterance_shape":dims(shape),"dtype":"float32",
                    **{f"{role}_{key}":records[role][source] for role in ROLE
                       for key,source in (("rows","utterances"),("valid","valid"))},
                    "repeat_bitwise_all_roles":all(row["repeat"]["bitwise_equal"] for row in records.values()),
                    "repeat_max_abs_error":max(row["repeat"]["max_absolute_error"] for row in records.values()),
                    "status":"VERIFIED",
                })


def create_generation(output, path, manifest):
    total=sum(row["utterances"] for row in manifest["shards"].values())
    repetitions=sum(len(row["repeat"]["indices"]) for row in manifest["shards"].values())
    exact=sum(row["repeat"]["bitwise_equal"] for row in manifest["shards"].values())
    replay = (f"18 个分片共复跑 {repetitions} 个索引，每个分片的复跑均逐字节一致。" if exact == 18 else
              f"18 个分片共复跑 {repetitions} 个索引，{exact} 个分片逐字节一致，全部通过误差门槛。")
    media=manifest["independent_media_evidence"]
    lines = [
        "# LYX V2 全量三模态干净特征生成报告", "",
        f"已生成并核验 18 个分片。固定的 21,141 条 Canonical 话语各保存三个模态，共 {total:,} 个模态行。",
        f"分片及运行收据位于实验目录 `{RUNTIME}/<dataset>/<modality>/`。GitHub 保存代码、验收报告和哈希。",
        "", "## 固定资产与输入", "",
        "五条链使用 `2fc72ca` 的经过验证的冻结资产，IEMOCAP 视觉使用 `207c8c4` 的 C100 第 39 轮权重。"
        "生成入口要求 Canonical、两份冻结清单、输入索引和文件哈希均通过预检。 [生成预检](preflight.py)",
        "",
        "提取器只接收无情绪标签的输入索引。Train／Validation 的已知或未知分类状态由独立已固定索引投影为"
        "布尔标记。Test 的监督掩码全为 false。所有角色走相同冻结前向，已保存未知标签话语原位置。",
        "",
        "IEMOCAP 视觉的 Train／Validation 复用已核验的 C100 像素缓存并重新做特征前向，Test 直接从原视频准备输入。"
        "音频按原始 WAV 或 MP4 重做冻结前端与上下文推理，文本和 MELD 视觉重新前向生成。",
        "",
        f"独立验收重哈希了 {media['original_media_files']:,} 个现有 WAV／MP4 源文件，共 {media['bytes_read']:,} 字节。"
        "文本的逐话语原始输入哈希来自预检索引中准确的 UTF-8 字节。音频和视觉的逐话语输入哈希记录对应原文件。"
        "同一源文件由多条话语使用时，话语 ID 和媒体边界仍由签名输入索引绑定。",
        "", "## 分片验收", "",
        "| 数据集／模态／角色 | 对话 | 话语 | 有效行 | 形状 | SHA-256 前 12 位 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for name,row in manifest["shards"].items():
        lines.append(f"| {name} | {row['dialogues']} | {row['utterances']} | {row['valid']} | {dims(row['shape'])} | `{row['sha256'][:12]}` |")
    lines += [
        "", "所有 NPZ 均以禁用 pickle 的方式重读。逐项检查了对话顺序、ID、话语索引、float32 形状、有限值、"
        "零占位、缺失原因、监督掩码、输入哈希列和分片文件哈希。" + replay,
        "", f"发布清单 SHA-256 为 `{sha256(path)}`。"
        " [完整发布清单](V2_FEATURE_MANIFEST.json) · [逐项验收代码](validate_release.py)",
    ]
    write(output/"V2_FEATURE_GENERATION_REPORT.md",lines)


def create_missing(output, manifest):
    lines=[
        "# LYX V2 缺失模态与监督掩码审计", "",
        "所有分片按 Canonical 保存全部话语。模态有效性由自身的 `valid` 标记控制。"
        "任何无效向量只保存零占位及非空 `missing_reason`。",
        "", "| 数据集／角色 | 总话语 | 文本有效 | 音频有效 | 视觉有效 | 三模态均有效 | 已知监督 | 未知监督 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name,group in manifest["availability"].items():
        dataset,role=name.split("/")
        t,a,v=(manifest["shards"][f"{dataset}/{modality}/{role}"] for modality in ("text","audio","visual"))
        unknown=group["unknown_supervision"] if role!="test" else "封存"
        known=group["known_supervision"] if role!="test" else "封存"
        lines.append(f"| {name} | {t['utterances']} | {t['valid']} | {a['valid']} | {v['valid']} | "
                     f"{group['fully_observed']} | {known} | {unknown} |")
    lines += ["", "### 缺失原因", "", "| 分片 | 原因 | 话语 |","|---|---|---:|"]
    for name,row in manifest["shards"].items():
        for reason,count in sorted(row["missing_reasons"].items()):
            lines.append(f"| {name} | `{reason}` | {count} |")
    lines += ["", "### 联合缺失", "", "以下三位依次是文本、音频、视觉。1 表示可用。","",
              "| 数据集／角色 | 可用性模式和话语数 |","|---|---|"]
    for name,group in manifest["availability"].items():
        present="，".join(f"`{key}` {n}" for key,n in group["availability_patterns"].items())
        lines.append(f"| {name} | {present} |")
    lines += [
        "", "`label_mask` 与模态有效性独立。Train／Validation 的未知情绪保留原位置，加载时目标为 -1 且监督掩码为 false。"
        "Test 只返回无标签特征。后续训练分别消费说话人、话语位置、各模态有效性和监督掩码。"
        " [掩码加载入口](training_inputs.py) · [完整分片登记表](V2_FEATURE_MANIFEST.json)",
    ]
    write(output/"V2_MISSING_MODALITY_AUDIT.md",lines)


def create_readiness(output, manifest):
    lines = [
        "# LYX V2 正式训练数据就绪判定", "",
        "`READY_FOR_M3NET_CMERC_TRAINING`。两套数据、三个模态、三个角色的 18 个分片均已生成并通过正式数据验收。",
        "", "两条文本均按固定顺序输出四层 1024。IEMOCAP 的音频为 1582、视觉为 C100 的 100，"
        "MELD 的音频为 300、视觉为 342。IEMOCAP C100 使用独立原生视觉输入配置，"
        "原发布模型的视觉权重和 342 维接口需与对应特征空间配套。 [六条链矩阵](V2_SIX_PIPELINE_FINAL_MATRIX.csv)",
        "", "训练数据加载入口校验发布状态、每个分片的哈希、ID 和掩码。模型接入时按数据集配置视觉输入宽度，"
        "使用明确的模态有效标记，并让未知情绪的监督掩码为 false。Test 标签保持封存。"
        " [训练数据加载入口](training_inputs.py) · [缺失模态审计](V2_MISSING_MODALITY_AUDIT.md)",
        "", "本轮验收限于冻结前向和数据接口，完整下游模型训练、干扰实验和 E0／E1 拟合未执行。"
        " [生成报告](V2_FEATURE_GENERATION_REPORT.md) · [最终发布清单](V2_FEATURE_MANIFEST.json)",
    ]
    write(output/"V2_TRAINING_READINESS.md",lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    manifest=read_json(args.manifest)
    if manifest["status"]!=READY or len(manifest["shards"])!=18:
        raise ValueError("Cannot render a completed release without all 18 accepted shards")
    create_matrix(args.output,manifest)
    create_generation(args.output,args.manifest,manifest)
    create_missing(args.output,manifest)
    create_readiness(args.output,manifest)


if __name__=="__main__":
    main()

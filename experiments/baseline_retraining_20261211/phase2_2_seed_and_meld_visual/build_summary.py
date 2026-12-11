"""Publish Phase 2.2 aggregates from completed, privately verified receipts.

Only aggregate JSON/CSV and test receipts are read here. No model, media,
utterance prediction, feature array or Test label is opened. Existing phase
publications are never overwritten. Run after both experimental lanes finish.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import xml.etree.ElementTree as ET


PARENT = '1382081727310ca3bdc1f9d9e6423a09c8c14846'
IMPLEMENTATION = '1f4269ffb30e43b06de0a7f118f9ea0d51ee115c'
BRANCH = 'baseline-retraining/phase2-2-seed-meld-visual-20261211'
REPORT = Path('experiments/baseline_retraining_20261211/phase2_2_seed_and_meld_visual')
METRICS = ('weighted_f1', 'macro_f1', 'accuracy', 'ece', 'brier_multiclass', 'nll')
SEEDS = {1475, 20261203, 20261204, 20261205, 20261206, 20261207}
GENERATED = ('FINAL_REPORT.md', 'DATA_SOURCE_MANIFEST.json',
             'VISUAL_EXECUTION_MANIFEST.json', 'VERIFICATION.json', 'SHA256_MANIFEST.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()


def check_history(guard_path):
    results = []
    for item in read(guard_path):
        root = Path(item['root'])
        require(git(root, 'rev-parse', 'HEAD') == item['head'], 'Historical HEAD changed')
        status = subprocess.check_output(['git', 'status', '--porcelain=v1', '-z'], cwd=root).decode()
        require(status == item['status'], 'Historical worktree status changed')
        require(all(sha(root/p) == h for p,h in item['dirty_hashes'].items()), 'Preexisting dirty bytes changed')
        results.append({'root': str(root), 'head_unchanged': True, 'status_unchanged': True,
                        'preexisting_dirty_file_count': len(item['dirty_hashes']),
                        'preexisting_dirty_file_bytes_unchanged': True})
    return results


def test_receipt(xml, log):
    root = ET.parse(xml).getroot()
    suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
    counts = {k: sum(int(s.attrib.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
    require(counts['tests'] > 0 and counts['failures'] == counts['errors'] == counts['skipped'] == 0,
            'Require complete passing unit suites with no skipped checkpoint tests')
    return {**counts, 'junit_sha256': sha(xml), 'log_sha256': sha(log)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--private', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    args = parser.parse_args()
    repo, private, evidence = args.repo.resolve(), args.private.resolve(), args.evidence.resolve()
    output, visual = repo/REPORT, private/'visual_v4'
    require(git(repo, 'branch', '--show-current') == BRANCH, 'Wrong publication branch')
    require(not any((output/n).exists() for n in GENERATED), 'Preserve existing publication')
    tracked_changes = git(repo, 'diff', '--name-status', PARENT).splitlines()
    require(all(x.startswith('A\t') for x in tracked_changes), 'An existing parent file was modified or removed')
    changed_paths = [x.split('\t', 1)[1] for x in tracked_changes]
    changed_paths += git(repo, 'ls-files', '--others', '--exclude-standard').splitlines()
    allowed = ('baseline_seed_visual_extension/', 'meld_visual_v4/', 'meld_visual_reconstruction_v3/',
               'meld_visual_coverage_expansion/', 'meld_denseface_v0_v3_audit/',
               'paired_inference/', 'visual_pilot/', str(REPORT)+'/')
    require(all(x.startswith(allowed) for x in changed_paths), 'Unexpected publication path')
    required = ('IEMOCAP_SEED_EXTENSION_REPORT.md', 'IEMOCAP_PER_SEED_RESULTS.csv',
                'SEED_20261203_DIAGNOSIS.md', 'MELD_VISUAL_V4_REPORT.md',
                'VISUAL_ABLATION_COMPARISON.csv', 'SPEAKER_MATCHING_DIAGNOSTIC.csv',
                'COVERAGE_AND_FAILURE_ANALYSIS.csv', 'HUMAN_REVIEW_MANIFEST.csv',
                'FROZEN_SOURCE_RECOVERY.json', 'PAIRED_VISUAL_DECISIONS.csv')
    require(all((output/n).is_file() for n in required), 'An experimental lane is incomplete')
    rows = csv_rows(output/'IEMOCAP_PER_SEED_RESULTS.csv')
    require(len(rows) == 12 and {(int(r['seed']),r['model']) for r in rows} ==
            {(s,m) for s in SEEDS for m in ('m3net','cmerc')}, 'Incomplete six-Seed cohort')
    summaries = csv_rows(output/'IEMOCAP_SEED_SUMMARY.csv')
    for summary in summaries:
        subset = [r for r in rows if r['model'] == summary['model']]
        require(len(subset) == 6 and all(int(r['epochs_completed']) == 80 for r in subset), 'Incomplete epoch budget')
        for metric in METRICS:
            values = [float(r[metric]) for r in subset]
            for suffix, expected in [('mean', statistics.mean(values)), ('sd_ddof1', statistics.stdev(values)),
                                     ('median', statistics.median(values))]:
                require(abs(float(summary[metric+'_'+suffix])-expected) < 1e-12, 'Summary arithmetic mismatch')
    locked = read(visual/'LOCKED_PROTOCOL.json')
    fusion = read(visual/'FUSION_RECEIPT.json')
    dense = read(visual/'DENSEFACE_RECEIPT.json')
    require(fusion['rows'] == 11098 and dense['dimension'] == 342 and dense['frozen'] and
            dense['encoding_failures'] == 0, 'Incomplete or invalid independent features')
    comparisons = csv_rows(output/'VISUAL_ABLATION_COMPARISON.csv')
    for r in dense['method_summaries']:
        require(r['selector_accepted'] == r['valid_features'] and r['unencodable_accepts'] == 0 and
                r['all_finite'] and r['native_dimension'] == 342, 'Feature validity differs from selector')
        published = [v for v in comparisons if v['split'] == r['split'] and v['group'] == 'all' and v['method'] == r['method']]
        require(len(published) == 1 and int(published[0]['technical_accepted']) == r['valid_features'], 'Published visual coverage differs')
    ctc = read(output/'CTC_ALIGNMENT_SUMMARY.json')
    require(ctc['verified_rows'] == 11098 and ctc['single_signature_verified'] and
            ctc['run_signature'] == fusion['ctc_run_signature'], 'CTC run incomplete or mixed')
    reviews = csv_rows(output/'HUMAN_REVIEW_MANIFEST.csv')
    require(reviews and all(int(r['completed_independent_human_cases']) == 0 for r in reviews), 'Unexpected human-review promotion')
    tests = {label: test_receipt(evidence/(label+'_TESTS.xml'), evidence/(label+'_TESTS.log')) for label in ('IEM','VISUAL')}
    workspaces = check_history(evidence/'WORKSPACE_GUARDS.json')
    test_sources = read(evidence/'FINAL_TEST_SOURCE_BINDING.json')
    require(test_sources['before_after_equal'], 'Source changed during final tests')
    require(all(sha(repo/p) == h for p,h in test_sources['files_sha256'].items()), 'Tested source changed after final tests')
    static = read(evidence/'STATIC_AUDIT.json')
    require(static['all_python_syntax_valid'] and static['git_diff_check_passed'] and
            not static['missing_reachable_training_imports'], 'Static/source closure verification failed')
    verification = {'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'tests': tests,
                    'all_relevant_unit_tests_passed': True, 'test_source_binding': test_sources,
                    'static_analysis': static, 'private_verification_root': str(evidence),
                    'iem_six_real_smokes': 6, 'iem_model_runs_audited': 12,
                    'new_iem_train_epochs': 480, 'reused_iem_train_epochs': 480,
                    'all_visual_masks_equal_selector': True, 'independent_denseface_dimension': 342,
                    'visual_unencodable_accepts': 0, 'workspace_protection': workspaces,
                    'parent_existing_files_modified_or_removed': False,
                    'test_labels_read': False, 'meld_downstream_training': False,
                    'learning_rate_search': False,
                    'limitations': ['No human visual correctness denominator', 'Validation checkpoint-selected scores are not Test scores',
                                    'Existing HypergraphConv invalid-escape deprecation warning was not repaired in frozen model code']}
    write(output/'VERIFICATION.json', verification)
    receipt_names = sorted(p.name for p in visual.glob('*RECEIPT.json'))
    stage_names = sorted(p.name for p in visual.glob('*SOURCE_MANIFEST.json'))
    upstream = Path(locked['old_root'])/'upstream'
    talk, light = read(upstream/'talknet/upstream_receipt.json'), read(upstream/'light-asd/upstream_receipt.json')
    vm = {'status': 'PENDING_HUMAN_REVIEW', 'host': locked['hostname'],
          'original_visual_freeze_git_head': locked['git_head'],
          'visual_new_files_were_uncommitted_at_freeze': True,
          'freeze_file_hashes_and_recovery_patches_are_authoritative': True,
          'locked_protocol_sha256': sha(visual/'LOCKED_PROTOCOL.json'),
          'frozen_code_sha256': locked['source_code_sha256'], 'policy': locked['policy'],
          'effective_sync_minimum_pairs': {'legacy_proxy': 4, 'new_heldout_helper': 8},
          'pool_sha256': locked['pool_sha256'], 'pool_tracks': locked['pool_tracks'],
          'roster_sha256': locked['roster_sha256'], 'yunet_reexecuted': False,
          'asd_reexecuted_for_this_phase': False, 'cached_scores_authenticated_on_same_tracks': True,
          'source_assets_sha256': locked['source_assets']['source_sha256'],
          'talknet': {k:talk[k] for k in ('official_repository','commit','checkpoint_sha256','input_protocol','training_overlap_risk')},
          'light_asd': {k:light[k] for k in ('upstream','weights','input_contract','training_overlap_risk')},
          'ctc': read(visual/'alignment/RUN_MANIFEST.json'),
          'ctc_final_receipt': read(visual/'CTC_FINAL_RECEIPT.json'),
          'denseface': dense, 'preencoding': read(visual/'PREENCODING_RECEIPT.json'),
          'fusion': fusion, 'receipts_sha256': {n:sha(visual/n) for n in receipt_names},
          'stage_sources_sha256': {n:sha(visual/n) for n in stage_names},
          'final_compute_launch': read(visual/'COMPUTE_FINAL_LAUNCH.json'),
          'final_compute_outcome': 'COMPLETE; FUSION_RECEIPT and DENSEFACE_RECEIPT verified',
          'source_recovery': {'path': 'FROZEN_SOURCE_RECOVERY.json','sha256': sha(output/'FROZEN_SOURCE_RECOVERY.json')},
          'private_root': str(visual), 'raw_inputs_or_vectors_uploaded': False,
          'ctc_is_meld_fair_inspired_not_same_weight_or_cross_clip_reproduction': True,
          'resolved_attempts_preserved': ['CTC missing-media None boundary, explicit reject and full rerun',
                                         'compute missing-media result variable shadow, regression before final run',
                                         'wrong-interpreter compute stopped before candidate output',
                                         'historical failure report Canonical/published index bridge, no selection change'],
          'test_accessed': False}
    write(output/'VISUAL_EXECUTION_MANIFEST.json', vm)
    source = {'schema': 'phase2_2_train_validation_evidence_v1', 'parent_commit': PARENT,
              'execution_complete': True, 'visual_90_percent_target_met': False,
              'ready_for_formal_meld_retraining': False,
              'branch': BRANCH, 'iem_execution_implementation_commit': IMPLEMENTATION,
              'iem_execution_source_lock_sha256': sha(private/'iemocap/execution_source/SOURCE_LOCK.json'),
              'iem_source_manifest': {'path': 'IEMOCAP_SOURCE_MANIFEST.json', 'sha256': sha(output/'IEMOCAP_SOURCE_MANIFEST.json')},
              'visual_execution_manifest': {'path': 'VISUAL_EXECUTION_MANIFEST.json', 'sha256': sha(output/'VISUAL_EXECUTION_MANIFEST.json')},
              'upstream_reuse_manifest': {'path':'UPSTREAM_REUSE_MANIFEST.json','sha256':sha(output/'UPSTREAM_REUSE_MANIFEST.json')},
              'frozen_configuration_sha256': sha(private/'iemocap/execution_source/FROZEN_CONFIG.json'),
              'allowed_splits': ['train','validation'], 'official_features_as_model_inputs': False,
              'iemocap_features': 'D fully reconstructed; unchanged signed inputs across all six Seeds',
              'meld_text_audio': 'COSMIC rebuilt text and MinMax B audio remain unchanged; no downstream model run',
              'historical_visual': 'V0 retained; independent V4 stored separately, no V0 feature-vector backfill',
              'new_seeds': [20261205,20261206,20261207], 'reused_seeds': [1475,20261203,20261204],
              'test_labels_read': False, 'test_forward_run': False, 'learning_rate_search': False,
              'human_review_status': 'PENDING_HUMAN_REVIEW', 'new_human_approved_identity_templates': 0,
              'publication_builder': {'path': str(REPORT/'build_summary.py'),'sha256':sha(Path(__file__))}}
    write(output/'DATA_SOURCE_MANIFEST.json', source)
    mtable = []
    for r in summaries:
        values = [f"{float(r[k+'_mean'])*(100 if k in METRICS[:4] else 1):.4f} ± {float(r[k+'_sd_ddof1'])*(100 if k in METRICS[:4] else 1):.4f}" for k in METRICS]
        mtable.append('|'+r['model']+'|'+'|'.join(values)+'|')
    methods = ('historical_v0_native_8fps','v0_fixed_pool','talknet','light_asd','v0_talknet','v0_light_asd','v0_both_asd','full_v4')
    vtable = []
    for method in methods:
        cells = []
        for split in ('train','validation'):
            r = next(x for x in comparisons if x['split']==split and x['group']=='all' and x['method']==method)
            cells.append(f"{r['technical_accepted']}/{r['total']} ({100*float(r['technical_coverage']):.2f}%)")
        vtable.append('|'+method+'|'+'|'.join(cells)+'|')
    total_tests = sum(x['tests'] for x in tests.values())
    sampled = sum(int(r['sampled_cases']) for r in reviews)
    text = f'''# Phase 2.2：IEMOCAP 六 Seed 与 MELD Visual V4

本轮执行完成；MELD 90%视觉覆盖目标未达到。IEMOCAP为Validation checkpoint选模结果，视觉全部保持 **PENDING_HUMAN_REVIEW**。仅Train/Validation，无Test前向或Test标签读取，无学习率搜索、无MELD下游训练。

## IEMOCAP：六Seed主结论

复用1475/20261203/20261204，新增20261205/06/07各M³Net和CMERC，共新增6项80轮训练及3份同Seed Train-only Difficulty。全部D自建特征、Weighted NLL、Canonical known-mask、LR1e-4/Adam/WD3e-5/Batch16/FP32/80轮/Dropout0.5及原BN、BiGRU、CC-MSCL-CSCL权重不变。Validation647条上下文中646条有已知标签；Train5163条中5112条有已知标签。未知话语保留上下文，监督资格为0。

|模型|W-F1 %|Macro-F1 %|Accuracy %|ECE15 %|多类Brier|NLL|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(mtable)}

以上为六Seed均值±样本SD(ddof=1)。Brier为每话语对六类别平方误差求和后取均值，不除以6；不能与二元正确性Brier混比。中位数、范围、每Seed完整值及配对差均已公开。12份Validation缓存与Canonical键/known-mask一致，原五指标及混淆矩阵精确重放，连续指标最大差为0；旧预测缓存原本未被selection单独签名，本轮登记first-use SHA，不能反向声称历史独立签名。

当前固定协议下M³Net六项均值全部更好。CMERC在W-F1/Macro-F1/Accuracy/ECE/Brier/NLL胜出的Seed数为2/0/2/3/1/3（分母均6）。W-F1平均差CMERC−M³Net=-1.5820pp，ECE差+1.7954pp。留一Seed时W-F1、Macro-F1、Accuracy、ECE、Brier的均值排名不反转；NLL仅去掉20261205时反转。因此没有CMERC跨Seed稳定优越性的证据，NLL结论对Seed尾部敏感。Seed共享同一Dialogue集合，这些统计描述训练随机性，不构成独立数据样本显著性检验。

20261203应保留。80轮、最早最佳checkpoint(M³Net26/CMERC69)、源码/输入/Teacher/梯度与监督Mask全部通过，没有客观技术故障。CMERC平均置信81.6217%、Accuracy70.4334%，差+11.1883pp，属于过置信观察；CC梯度较大不能识别其因果来源。新增20261205的CMERC ECE15.4160%反而更高。去掉20261203后六项均值仍是M³Net更好，不能将整体结论归因于该Seed。详见IEMOCAP_SEED_EXTENSION_REPORT.md、SEED_20261203_DIAGNOSIS.md和完整160行曲线。

## MELD：同冻结轨迹池实际对照

全部7方案复用已签名V3 standard_tracks，YuNet检测结果、SFace身份和25FPS/16kHz ASD评分固定；不复用8FPS输入跑ASD，不重跑检测/ASD。实际新计算全11098条嘴动/同步和CTC，并对9023条正身份候选轨迹独立运行冻结342维DenseFace。14个split×method输出掩码逐键等于选择结果，0不可编码、0非有限特征，无V0向量回填。

|方案|Train技术有效特征|Validation技术有效特征|
|---|---:|---:|
{chr(10).join(vtable)}

`historical_v0_native_8fps`仅为历史原生前端参考。七组共同池中的`v0_fixed_pool`是固定框代理回放：原landmark/逐帧身份证据未完整缓存，不能声称等价原生V0。旧下游official AND rebuilt掩码另为2786/9989(27.89%)、421/1109(37.96%)；V4独立掩码不再因官方缓存零值拒绝新特征，官方向量不作为模型输入。这些不同覆盖口径不混合。

同池净变化显示：在V0代理上加入TalkNet增加1974/239条(Train/Val)，加入Light-ASD增加1956/245条；双模型一致路径增加1639/206条。反过来，在TalkNet路径上增加V0嘴动/同步备用路径净增加931/104条，在Light-ASD上增加1013/113条，说明两类证据提供覆盖上的互补。这里是技术接受净变化，不是真实正确新增；跨镜头身份冲突可能造成双向变化，完整paired both/only/neither见PAIRED_VISUAL_DECISIONS.csv。融合按同一候选轨迹的身份、ASD或嘴动/同步证据择优和回退，不能理解为话语接受布尔并集。双模型一致仍可能共同出错。

SFace所有主候选都要求目标cos≥0.45、第二候选margin≥0.12，并排除强身份冲突。它控制Canonical身份，不能被“有脸正在说话”替代。现有6角色84模板的身份资格条件上限仅Train8306/9989(83.15%)、Val953/1109(85.93%)；新增实际审核模板0。进一步固定当前轨迹池和身份门槛后，存在正向目标身份轨迹的实际样本仅6710/9989(67.17%)、784/1109(70.69%)，这是当前门控下更紧的资格上限。这些上界与目标可见率或真实可恢复上限不同。即使现有13个有≥2技术候选Dialogue的长尾角色未来全部经人审获批，资格上限也仅为Train85.68%、Val92.88%，Train还需补充长尾身份锚点。

嘴部活动沿用lower-minus-upper运动定义，新同步加入秒单位时间、镜头/静音约束、±0.24s lag及早段选lag/后段确认；旧V0本来已有±0.125s搜索，不能把支持lag本身当首次创新。Legacy代理最少4对，新heldout helper实际最少8对；沿用相关阈值0.15，没有为了覆盖率事后降低阈值。

Full实测仅9.65%/10.55%，不宜作为高覆盖默认替代。CTC置信及无未展开数字条件自身上限55.10%/57.98%，叠加身份、ASD和留出同步进一步收紧。CTC低信不能当作真实不同步或视觉不可恢复证据；本轮没有分离每个Full新增门控的因果效应。所用现成本地HF Wav2Vec2权重与MELD-FAIR官方torchaudio权重不同，采用片段内标准CTC；没有跨片段重映射或新检测，不能恢复落在现有视频之外的人脸，不能宣称完整官方复现。

DenseFace编码器与权重保持冻结，但本轮裁剪是既有observed框的64×64灰度，不是历史landmark对齐；每轨最多32个真实观察帧，按实际编码帧数加权，多轨话语可超过32帧。部分技术接受话语仅2个真实编码帧，特征数值有效不代表视觉证据充分。仅使用standard池，未加入已有improved池，是本轮固定检测控制的范围限制。后续需独立审查裁剪几何、短轨迹和缺失模式，不能直接替换旧模型输入。

## 人工审核、下一阶段与边界

实际生成{sampled}个去重分层盲审case，覆盖新增接受、原接受、身份歧义、音画未确认、无稳定轨迹；候选开发和确认Dialogue隔离，审核只抽确认组。原媒体通过本地链接及联系表供审，行政映射在审核包之外，审核者看不到method/score/stratum。人审完成数为0，因此身份/主动说话人准确率、新增正确接受率、误接受率、真正不可恢复数及估计误差均不可估计；Train/Val各1条源视频缺失是已确认的资产缺失。未来总体估计应考虑分层抽样权重，并按Dialogue聚类分析审核不确定性，不能把相关话语当独立审核样本。

下一阶段优先盲审`v0_both_asd`，并以覆盖更高的`v0_talknet`、`v0_light_asd`作配对对照；它们是候选，尚未被证明身份精度更好。保留V0作为当前正式历史输入；Full CTC只保留为保守诊断对照。先补经独立人审的Train长尾角色身份锚点，再检验同步/CTC拒绝的真假原因。没有人工准确率证据，无法判断覆盖增加是否伴随误匹配上升，也不具备直接开展正式MELD下游M³Net/CMERC重训练的质量依据。

IEMOCAP训练流程已具备可复现的后续受控搜索条件，但当前结果不支持预设CMERC必优；本轮没有进行或自动启动学习率搜索、损失改权重、MELD下游训练或Test。完成Phase2.2后停止，等待下一阶段指令。

## 交付与验证

新增执行/统计代码位于baseline_seed_visual_extension/，视觉代码及测试位于meld_visual_v4/；复用旧3个Seed、完整签名ASD/轨迹缓存和60个原样小型源码依赖，没有重复训练旧Seed或重跑检测/ASD。模型主体、旧特征和历史报告未修改，已有未提交修改和三个历史工作树均通过保护核验。

相关完整回归套件共{total_tests}项通过（IEM/指标{tests['IEM']['tests']}，视觉/历史复用{tests['VISUAL']['tests']}），包括官方ASD真实权重的合成输入测试，以及42例独立穷举CTC路径核验。视觉环境借用已有pytest工具路径，Torch/NumPy仍来自原multimodalerc310，未安装依赖；IEM保持Torch1.13.1+cu117。原模型一条invalid-escape弃用警告保留。

源码冻结后修复的缺媒体边界、compute列表遮蔽及附加失败报告的索引桥接均有回归与独立来源收据，原失败尝试保留；错误解释器启动在候选输出前终止。原冻结、预编码和实际compute源码可从公开patch双向逐字节恢复。详细来源见DATA_SOURCE_MANIFEST.json、VISUAL_EXECUTION_MANIFEST.json和FROZEN_SOURCE_RECOVERY.json，公开文件/新增源码哈希见SHA256_MANIFEST.json。全部权重、媒体、人脸图、身份向量、逐样本特征/预测/标签及大缓存留在私有目录，没有上传。
'''
    (output/'FINAL_REPORT.md').write_text(text)
    code_paths = set(git(repo,'diff','--name-only',PARENT).splitlines())
    code_paths.update(git(repo,'ls-files','--others','--exclude-standard').splitlines())
    code_paths = sorted(p for p in code_paths if (repo/p).is_file() and not Path(p).is_relative_to(REPORT))
    require(all(Path(p).suffix in ('.py','.json') for p in code_paths), 'Unexpected code artifact')
    public = {p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'SHA256_MANIFEST.json'}
    require(all(Path(n).suffix in ('.md','.csv','.json','.py','.patch') for n in public), 'Unexpected report artifact')
    require(all((output/n).stat().st_size < 2_000_000 for n in public), 'Large public artifact')
    write(output/'SHA256_MANIFEST.json', {'algorithm':'SHA-256','self_excluded':True,
          'report_directory':str(REPORT),'public_files_sha256':public,
          'added_code_sha256':{p:sha(repo/p) for p in code_paths},
          'scope':'Only new phase reports/aggregates/source/tests; no media, weights or per-utterance arrays'})
    print(json.dumps({'public_files':len(public)+1,'added_code_files':len(code_paths),
                      'tests_passed':total_tests,'human_visual_reviewed':0,'test_accessed':False}))


if __name__ == '__main__':
    main()

# MELD Mask 传播测试

`python -m downstream_v2.smoke --output downstream_v2/MELD_MASK_SMOKE_RECEIPT.json` 在 PyTorch 1.13.1+cu117 的 CPU 环境运行通过。随机 Seed 为 20261203。调用生产数据入口和两套适配模型，以各自损失实际执行反向。整个检查使用合成夹具和 MELD Train、Validation 少量样本，优化器更新次数为 0，未读取 Test 标签。[运行程序](smoke.py) · [运行收据](MELD_MASK_SMOKE_RECEIPT.json)

| 输入 | 真实话语 | 无效视觉 | 无效音频 | M³Net / CMERC |
| --- | ---: | ---: | ---: | --- |
| 三模态全部有效 | 8 | 0 | 0 | 通过 / 通过 |
| 仅视觉缺失，整条 5 话语对话缺失视觉 | 8 | 5 | 0 | 通过 / 通过 |
| 视觉和音频缺失，包含整条对话和另一内部话语 | 8 | 6 | 6 | 通过 / 通过 |
| 对话内有效与缺失交错 | 8 | 3 | 1 | 通过 / 通过 |
| Canonical Train，对话 1、3 | 16 | 4 | 0 | 通过 / 通过 |
| Canonical Validation，对话 1041、1042 | 9 | 6 | 0 | 通过 / 通过 |

真实样本先通过已验收特征的哈希和结构校验，再按对话顺序取符合小样本跨度、含有效及无效视觉的对话。四种合成输入各有一个未知目标，两条对话的长度为 5、3。监督结果始终只包括 7 个真实有标签位置。修改所有未知及 padding 目标至越界值后，两模型分类损失差均为 0，CMERC 的排序、模态对比及上下文对比各项也完全相等。未知和 padding 位置的分类 logits 直接监督梯度为 0。未知话语的来源特征仍可作为上下文。[运行收据](MELD_MASK_SMOKE_RECEIPT.json) · [MELD 监督损失](objectives.py) · [CMERC 损失](cmerc_adapter.py)

在虚拟前向里把所有无效模态或 padding 的原始数值改成 `NaN`，两模型各输入的分类 logits 最大差均为 0。所有案例的反向有限，无效模态原始输入梯度为精确 0。两模型均通过 qmask、umask、modality_valid 未被修改及逐话语输出顺序检查。对话单独前向时保留相同 padding 宽度，与同批真实输出最大差分别不超过 `1.21e-7` 和 `1.20e-7`。真实话语 softmax 输出均有限、非负、归一。[运行收据](MELD_MASK_SMOKE_RECEIPT.json)

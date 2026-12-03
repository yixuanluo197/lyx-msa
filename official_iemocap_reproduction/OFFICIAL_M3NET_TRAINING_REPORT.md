# IEMOCAP 官方特征 M³Net Baseline 训练报告

正式训练覆盖四组，每组五个固定 Seed，每次 80 Epoch。所有组使用官方三模态缓存和同一 Canonical 数据，按发布 Train 遍历和话语顺序组织批次。最佳权重由共同 646 条 Validation 的 Weighted-F1 决定，同分取最早。四组 Seed 20261203 先完成从 M³Net、难度到 CMERC 的端到端验收，通过后运行其余四个 Seed。

固定参数为两层双向 GRU、四路 BN、低频三层／高频四层、dropout 0.5、最多每批 16 个对话、Adam 学习率 1e-4、weight decay 3e-5、IEMOCAP 六类加权 NLL。 [正式配置](train.py)

| 组别 | Seed | 最佳轮 | Validation W-F1（共同） | Test W-F1（共同） | Test W-F1（缓存） | best SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| official_cache | 20261203 | 26 | 68.908 | 66.873 | 66.887 | `a8d06a8c18b24cdb30fe9d048ee145a9d60c2ee4fa58bbe168d448a734646d02` |
| official_cache | 20261204 | 67 | 69.874 | 65.475 | 65.427 | `4f76c406655f62587e12706001c2ef16bdeffd884fffbc98c661962f09d54de8` |
| official_cache | 20261205 | 51 | 67.379 | 67.760 | 67.709 | `87d141c927fd462895a9758de3a7ab47ecfda64635021244c64ea0f77bd7f4c9` |
| official_cache | 20261206 | 19 | 70.768 | 67.017 | 66.970 | `716d5693c2226b42b68690621923c7cd3b9bdc3faa6115a9b4faead7b0fbdbb0` |
| official_cache | 20261207 | 38 | 71.780 | 67.405 | 67.356 | `f9033ac22140c472792efae800b6a95bd05694d38ed2720dd49d4ab1b8210289` |
| official_lyx | 20261203 | 48 | 69.379 | 67.597 | 67.544 | `229506f779901143e2b01873db86d89c9ffb71244b514dcfb4d00ec1acdb0842` |
| official_lyx | 20261204 | 80 | 71.116 | 66.020 | 65.970 | `118222fcfec2f658f73e9267eff993b317ef8b217d92b18ad879a1c9b49b3c4f` |
| official_lyx | 20261205 | 55 | 67.378 | 68.421 | 68.368 | `045769422942c00aa5591fe7656964dc2d300db152d873d0294f381a082a9193` |
| official_lyx | 20261206 | 22 | 73.728 | 66.233 | 66.185 | `3e6a9bb4756e5a0b099ca235d377269c92b780a37ec317f8c38ba749e99b8621` |
| official_lyx | 20261207 | 27 | 70.213 | 68.862 | 68.816 | `4b1ec070b4549b5f5f5e031467ddc5e33bd0ac43f0e7fda0cd5d4f53396a6da6` |
| mask_cache | 20261203 | 65 | 68.405 | 68.468 | 68.417 | `f9bc13434a16fd21267243fcee03cd1da766b5b5b897c9a0feffc98bbad6b448` |
| mask_cache | 20261204 | 57 | 68.244 | 65.699 | 65.651 | `2507cc96eeedf312c7f67183a88dce293bfe31f4ce43a51552c2350b208dab8f` |
| mask_cache | 20261205 | 51 | 68.220 | 66.363 | 66.381 | `9a91de616379253ba66a3d8f6367133c0bc03decf10571283d873a9c7c84b6b0` |
| mask_cache | 20261206 | 33 | 68.886 | 65.976 | 65.930 | `e2d260429d35ebadf6b338cc2182150c9db89b0ce08f1d07fffc3321638d662c` |
| mask_cache | 20261207 | 33 | 68.768 | 67.046 | 66.998 | `0c8bf80cc0f832a24d1a53d613261e9b77a08be4e1df24848f084f1f288e4618` |
| mask_lyx | 20261203 | 41 | 69.736 | 67.100 | 67.051 | `a516e569c900f748fdab0f254cad60923ba9231dbee7e6ff1ae00503bdf9e6dd` |
| mask_lyx | 20261204 | 70 | 70.753 | 64.879 | 64.829 | `345c99381d4dec19856967eeba74e98a2fc4dedbb355b1263f0d6887ca4ce3b3` |
| mask_lyx | 20261205 | 43 | 70.059 | 66.961 | 66.904 | `f6eceacc3e2befa3462dbf3a2e643325029e1b0a51c175503cfa1992eb9d8630` |
| mask_lyx | 20261206 | 66 | 69.651 | 65.126 | 65.076 | `cbeff0edcb844f4a79ff2af13dae0ba8771ffde104251781e11aafaba81e4701` |
| mask_lyx | 20261207 | 34 | 69.556 | 67.562 | 67.514 | `1ba0aad4d0f4228e6d302652d8aa99a0530a3da61df9064ebf4d5c4df4552d30` |

模型、末轮权重、有效配置、逐轮损失和选择收据按组与 Seed 保存。报告只发布分类指标及校验摘要。 [全量指标](OFFICIAL_IEMOCAP_CLASSIFICATION.csv) · [产物 SHA-256](OFFICIAL_RUN_SHA256.json)

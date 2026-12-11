# SAE 论文与得分复核

审阅日期为 2026-12-11。论文来自用户提供的 `Nature_2026_Ouroboros (9).zip`，主要审阅 `sections/G-5.tex`、`sections/I-method.tex` 的 SAE 小节，以及摘要、讨论和总览中的 SAE 表述。论文压缩包的 SHA256 与章节清单记录在 `paper_provenance.json`。

本轮从当前保存计数独立复算四个实验组的 F1，从保存的 token 曲线和最大激活独立复算 kinase 案例，并从本地 PDB 坐标重新测量结构案例距离。执行记录见 `paper_scores_recomputed.json` 与 `structure_measurements_recomputed.json`。复算入口为 `recompute_paper_scores.py`。本轮验证范围是保存结果的计数、统计汇总和缓存激活分析，训练与模型前向全链路仍依赖既有实验记录。

## 主 F1 数值

| 表示与模型 | 335 概念平均 F1 | 224 non-AA 概念平均 F1 |
|---|---:|---:|
| P2T projection real | 0.1303262292 | 0.1205278731 |
| P2T projection randomized | 0.0895510425 | 0.0438064917 |
| Text decoder real | 0.4986224406 | 0.5009297580 |
| Text decoder random-self | 0.0221165444 | 0.0172946427 |

四张源表的逐概念 F1 与计数复算的最大误差为 2.22e-16。源文件 SHA256 已写入 JSON。论文正文的 0.121/0.044 与 0.501/0.017 均正确。

对 224 概念配对 Wilcoxon 复算，projection 双侧 P 为 2.6079458e-22，paired rank-biserial 为 0.8281064。Decoder 双侧 P 约 3.99e-37，paired rank-biserial 为 0.9990613。直接读取十进制 F1 与从整数重新计算会因浮点并列秩产生极小 P 值差异，均支持论文给出的有效位数。

Projection 的 precision 在残基上计数，non-AA recall 在注释实例上计数。Decoder 的 TP/FP/FN 在蛋白上计数，以每条蛋白全部生成内容 token 的最大激活作为特征值。两者各自适用的指标定义必须随结果保存。224 是概念等权宏平均。全 validation 决定 feature、阈值和 feature maxima，test 应复用这些锁定量。

当前 `evaluate_validation20.py` 的 `is_aa_level()` 使用名称匹配，将 `Active site`、`Cofactor`、`Glycosylation`、`Modified residue`、`amino_acid`、`Disulfide bond` 分为 aa_level。论文 I-method.tex 将分组概括为“任意单残基概念”并漏列 Cofactor，建议按实际命名规则描述。335 个合格概念中 111 属 aa_level，224 属剩余分组。

## Kinase 案例

本轮读取 `cache/test_protein_concepts_locked449_v1/` 的真实标签，以及 `text_alignment_v1/level4_test_locked_v1/protein_feature_maxima.npz`。f6919 对 kinase 标签的 AUC 为 0.9874703215，阳性 72、其余 20,825，支持论文四位小数 0.9875。

随后读取 48 个 `token_curves_test_v1` 分块和冻结词面匹配事件。68 条 kinase 阳性且存在提及的蛋白中，68 条全句激活最大值落在该蛋白 kinase 概念所有匹配短语的并集内。P00540 确实为按峰值排序的中位秩案例，峰值 token 索引 11，归一化激活 0.89404296875。它有两段匹配区间 `[5,13)`、`[14,23)`，索引使用零起点。

这与 2026-09-22 档案中的 occurrence-level 统计采用不同单位。新 `decoder_case_sweep.py` 按蛋白合并多个 mention spans，构造 phrase-token share 的 Poisson-binomial 对照，并扫描 57 个 features。论文应明确 protein-level span union。应将新版 sweep 与绘图代码纳入归档。

目前 case sweep 将 f6919 归入 B 级。其 AUC 和局部对齐均强，但它在 449 个标签中有其他 AUC 更高的概念，因此专一性和单义性仍有范围限制。案例分析同时查看 validation 与 test，属于冻结主得分后的描述性分析。固定词面规则提供观察性局部对齐证据。

## Projection 结构案例

Q0JB88 的 f3599 共有 9 个过阈值残基，均为 Cys。其中 8 个在注释的 133–217 区间内，第 9 个为区间外 C413。该域标签覆盖 85 个残基，因此八个 Cys 全命中与域内残基召回 8/85 可以同时成立。展示中应准确交代使用的域注释粒度。

由 PDB 的 SG 坐标独立复算，两个四硫质心的 ligand-to-centroid 距离范围为 2.174318–2.389608 Å，支持论文的 2.17–2.39 Å。质心按预设四个配体坐标平均生成。AlphaFold 坐标为预测结构，图中几何中心承载推定配位位置的含义。

Q9SUV6 的 f5044 过阈值残基为 C46、C57、C69、C70、C83、C85、C106、C114，覆盖全部八个被二硫键标签标记的 Cys。预测结构形成四个短 SG–SG 接触，距离为 2.010684、2.018753、2.043337、2.028228 Å。

这里有需要修正文稿的具体问题。短接触为 46–83、57–69、70–106、85–114，其中只有 57–69 与 70–106 对应保存注释的配对。另两条注释配对为 46–85 与 83–114，在预测结构的距离为 9.746114 与 10.783908 Å。正文可写“八个带二硫键注释的 Cys 与预测结构四个短 S–S 接触对应”，并交代其中两条配对与注释不同。图注中的“four native sulfur-sulfur contacts”和完全正确拓扑的暗示应改为预测结构中的接触。此差异可由 `structure_geometry.json`、`disulfide_SS_distances.tsv` 和 PDB 复核。

## 方法与结论边界

论文 Methods 已披露随机 projection 的 dead features 和 random-self 仅覆盖 6.7% test 蛋白，这是必要背景。归档还应保留以下实验差异。

- Projection 直接使用原投影激活。Decoder 使用从训练样本估计并冻结的 center 和单个 RMS scale。
- SAE 重建项使用每个样本的欧氏范数再求平均。L1 为 feature 绝对值之和再对样本求平均。数学形式、warmup 和字典列单位范数约束应跟代码一致。
- Real decoder 使用自己的 greedy 输出，通过 teacher-forced replay 提取 block[23]、final norm 之前的状态，保留并统计 replay mismatch。
- Random decoder 使用自己的输出并剔除 PAD/EOS。real 的训练为 293,802 更新，random-self 为 61,983 更新，前缀、内容覆盖和有效训练 token 预算各有差异。
- 所有 224 概念之间存在标签相关性。概念配对 P 值只反映现有一组训练与随机化条件下的概念分数差异，跨 seed 和跨同源家族泛化仍需相应设计。
- 当前对照针对训练模型和逐 tensor 置换模型。正文“bidirectional training induces”和“bidirectional coupling organizes”涉及双向耦合的归因，需要与具体匹配消融证据连接。现有 SAE 检查直接支持冻结模型中的可预测概念、局部结构关联与文本对齐。

## 归档必须覆盖的论文分析入口

除两路 canonical SAE 训练、validation 锁定与 test 评价外，保留 `decoder_case_sweep.py`、`decoder_case_figures.py` 及其 text-alignment 上游入口。Projection 应保留当前 showcase 的统计、结构测量与最终渲染所需依赖，特别是 `showcase_24_struct_figures.py` 中的坐标测量逻辑和现行最终面板入口。本归档按调用链保留训练、评分和当前论文案例所需入口。

四臂主比较目前存在于 `results/combined_f1/` 的 summary 与 source TSV 中。归档根目录的 `verify_scores.py` 使用 `evidence/` 中的轻量输入完成独立验收。完整训练与重放输入见模块 README。

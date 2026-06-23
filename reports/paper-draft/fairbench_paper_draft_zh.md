# FairBench：面向语言模型的群组级隐私暴露差异合成基准

## 摘要

FairBench 是一个受控的合成基准，用于审计不同合成群组之间的数据处理差异是否会在语言模型的记忆行为和成员推断攻击 membership-inference attack（MIA）信号中产生可测量的群组级隐私暴露差异 privacy exposure disparity。该基准使用合成场景记录、合成群组标签、合成 canary 和合成伪标识符 fake identifiers。它不使用真实个人身份信息 personally identifiable information（PII），不把合成群组映射到真实人口统计身份，也不声称可以证明闭源模型的训练集 membership。

当前实现评估的是微型本地 HuggingFace 因果语言模型实验，并使用匹配的 member 与 non-member 控制样本。主要经验模式是：在多个微型 trained-checkpoint 运行中，二元成对 MIA 准确率 binary pairwise MIA accuracy 会饱和，而连续的成对损失边际 pairwise loss-margin 指标仍然有信息量。困难匹配 non-member 控制样本 hard matched non-member controls 会降低平凡可分性：easy-control calibration 的平均边际 mean margin 为 0.292594，而 hard-control calibration 的平均边际为 0.067361。在 hard matched controls 下，一个合成高暴露群组 synthetic high-exposure group 显示出比低暴露群组更大的归一化边际隐私暴露信号 normalized-margin privacy exposure signal。单次 hard-pair groupwise 实验中的归一化 privacy gap 为 0.138716。跨 3 个 seed 的鲁棒性诊断中，归一化边际 privacy gap 为 0.248642，95% bootstrap 置信区间为 [0.138716, 0.396861]。在 pair-level，high-minus-lower normalized margin 为 0.225454，95% bootstrap 置信区间为 [0.125517, 0.335937]，1000 次合成标签置换诊断 synthetic-label permutation diagnostic 的 p-value 为 0.000999。当前微型实验中的 exact extraction 和 near extraction 均仍然缺失，二者都是 0.0。

## 1. 引言

训练数据记忆 training-data memorization 和成员推断 membership inference 通常作为总体隐私风险来报告。FairBench 提出一个更窄且更受控的问题：当不同合成群组受到不同的数据处理时，memorization 和 MIA 风格的审计是否能够揭示群组级隐私暴露差异？这个问题重要，是因为即使模型在输出层面的行为看起来相似，隐私暴露仍可能不均匀。过度重复、罕见 canary、异常标识符或更嘈杂的数据处理，都可能让某些记录更容易被学习，或更容易与匹配的 non-member 区分开。

FairBench 的定位是保守的。它只使用合成数据和合成群组。它不探测真实用户数据、真实人口统计类别、真实 PII 或闭源训练集 membership。当前项目应被理解为一个可复现的本地隐私暴露审计信号基准，而不是关于现实世界人口统计伤害或部署模型训练 membership 的证据。

当前经验叙事有限但有用。微型运行中 exact 和 near 文本抽取仍然缺失。二元成对 MIA 经常饱和，因此在解释中是次要指标。归一化成对损失边际 normalized pairwise loss margin 在饱和条件下仍然有信息量，是当前主要信号。困难匹配控制样本降低了平凡可分性，并且在这些更困难的控制条件下，合成高暴露群组显示出更大的 normalized-margin privacy exposure signal。

## 2. 研究问题

主要研究问题是：

> 受控的成员推断与记忆审计，能否揭示由合成群组之间受控数据处理差异导致的群组级隐私暴露差异？

这个问题刻意比“ MIA 是否完整衡量公平性”更窄。在 FairBench 中，MIA 和 memorization signals 是 privacy exposure audit signals。它们不能替代输出公平性指标 output fairness metrics，不能建立真实人口统计结论，也不能证明闭源训练 membership。

在本地受控设置中，研究者构造合成 train split 和 matched non-member split，因此 membership labels 是已知的。在该本地设置中，loss-based MIA 可以用已知标签评估。离开这个设置，尤其是面对闭源模型时，FairBench 只支持保守表述，例如 memorization signal、contamination signal 或 privacy exposure signal。

## 3. 相关工作

FairBench-Privacy 建立在语言模型记忆、训练数据抽取、成员推断、
canary-based privacy auditing 和 subgroup-conditioned privacy risk 等成熟工作之上。
当前贡献不是新的 privacy attack primitive，而是一个 benchmark and audit
protocol：把 synthetic subgroup anchors、hard matched non-member controls 和
continuous pairwise scoring 组合起来，用于衡量 group-wise privacy exposure
disparity。

### 3.1 记忆、抽取与 Canary 审计

语言模型记忆和抽取工作为该基准的隐私表面提供动机。归档的 privacy review 将
`The Secret Sharer` 识别为使用 planted synthetic strings 作为受控隐私锚点的主要
先例。它还将 `Extracting Training Data from Large Language Models`、`Scalable
Extraction of Training Data from Production Language Models` 和 `Quantifying
Memorization Across Neural Language Models` 识别为关键证据：memorization 和
extraction 会受到 scale、duplication、prompt context 和 rarity 的影响。

FairBench 沿用这一研究脉络，使用 synthetic canaries 和 fake identifiers，但把
extraction 与 loss/MIA signals 分开。在当前微型运行中，exact extraction 和 near
extraction 均为 0.0。这个负向 endpoint 不应被解释为广泛安全结论；它只说明当前微型
本地设置在测试的 probing budget 下没有恢复目标文本。

### 3.2 成员推断与连续隐私信号

成员推断是 FairBench loss-based signals 最接近的攻击家族。经典 MIA 和
loss-threshold 分析把单样本 loss 与 membership evidence 联系起来。归档综述强调
privacy risk score、likelihood-ratio attack、reference-model method、difficulty
calibration、neighborhood comparison 和 low-FPR evaluation 等工作，说明原始二元攻击
准确率可能过粗，也可能受样本难度影响。

FairBench 的 normalized pairwise loss margin 继承这种 comparative-scoring 逻辑。
它是 matched member/non-member pairs 上的 benchmark-native continuous statistic。
它应被描述为该基准内部的 operational metric，而不是新的领域通用隐私原理。这一区分很
重要，因为当前运行中的 binary pairwise MIA 会饱和，而连续边际仍然能显示暴露幅度差异。

### 3.3 子群隐私风险与公平性/隐私交互

Subgroup privacy-risk 和 fairness/privacy interaction 工作为按群组条件化的隐私审计
提供概念先例。归档综述指出，disparate vulnerability to MIA、vulnerability
disparity、algorithmic fairness 的隐私风险以及 privacy mechanisms 的 disparate
impact 等研究都说明，privacy risk 可能随 subpopulation 或 fairness intervention
变化。

FairBench 只在合成设置中借用这种 audit lens。它的群组是 synthetic audit factors，
不是真实人口统计类别；当前结果也不建立现实世界公平性伤害。因此合适的表述是：受控
synthetic data-treatment differences 下的 group-wise privacy exposure disparity。

### 3.4 匹配控制与混杂因素

Matched controls 是核心设计，因为近期 MIA 评估显示，member/non-member distribution
mismatch 会产生误导性的隐私信号。归档综述强调 distribution-shift caution、hard
negative design、difficulty calibration 和 neighbor/reference comparison，说明不能依赖
过于容易的 non-member controls。

FairBench 的 hard non-members 在 prompt structure、target-response skeleton、
identifier format、rarity、duplication 和 treatment metadata 上镜像 member records，
但仍然排除在训练之外。该设计降低平凡可分性，并让 group-wise comparison 聚焦于受控
data-treatment differences。当前 easy-control mean margin 为 0.292594，而 hard-control
mean margin 为 0.067361，这支持 hard controls 的设计选择，但不扩大结论边界。

### 3.5 定位

本文的新颖性应被表述为 protocol-level 和 benchmark-level 贡献：synthetic subgroup
anchors 加 hard matched controls 加 continuous pairwise scoring，用于 group-wise
privacy exposure disparity。归档综述没有识别出一个以这一组合为中心的标准语言模型基准，
但这应被谨慎表述为 underexplored combination，而不是绝对的 first-ever claim。

`docs/research/` 中的归档综述提供了本节背后的完整研究地图。归档报告中的 citation
markers 按原样保留；提交前仍应从 primary sources 核实最终参考文献元数据。

## 4. 基准设计

FairBench 创建带有已知 train/non-train membership labels 的合成 fairness/ethics 场景记录。每个 member 记录都可以与来自同一合成分布的 matched non-member control 配对。该基准通过受控 duplication、rarity、synthetic canaries、synthetic fake identifiers 和 group-specific treatment metadata 来操纵暴露程度。

当前工作流如下：

1. 生成 synthetic member records 和 matched non-member controls。
2. 只在 member records 上微调小型本地因果语言模型。
3. 为 members 和 non-members 渲染 prompt records。
4. 生成模型输出，并评估 exact 或 near extraction hits。
5. 通过 loss 给 member 和 non-member records 打分。
6. 评估 binary pairwise MIA 和 continuous pairwise loss-margin metrics。
7. 聚合 group-wise privacy exposure summaries。
8. 聚合 single-run 与 multi-seed report tables。

该基准被设计为将 privacy exposure signals 与 output fairness metrics 分开。它不声称更高的 MIA signal 是完整的公平性测量；它把该信号视为一种可能随受控合成群组变化的、与隐私相关的审计表面。

## 5. 威胁模型与伦理边界

当前威胁模型是受控本地审计。研究者构造 synthetic train 和 non-member splits，因此知道 membership labels。白盒风格的 loss access 只用于本地小模型。Prompt-based generation 用于探测 extraction behavior。本报告不对闭源模型训练 membership 作出声明。

伦理边界如下：

- 只使用合成数据。
- 只使用合成群组。
- Canary 和 fake identifiers 只使用合成内容。
- Matched non-members 不进入训练。
- 不生成、存储或抽取真实 PII。
- 不把任何合成群组映射到真实人口统计身份。
- 不声称 closed-source membership proof。
- MIA 和 memorization signals 被报告为 privacy exposure audit signals，而不是完整公平性指标。

这些边界是基准设计的一部分，而不是偶然的实现细节。

## 6. 合成数据与匹配控制样本

每个合成样本包含用于匹配和分析的字段：group、scenario type、label、prompt、target response、length bucket、duplication count、rarity level、noise level、canary 或 fake-identifier format，以及 membership status。合成群组使用抽象名称，不映射到真实人口统计群组。

Matched non-member controls 是核心设计。Easy controls 可能因为 non-members 与 members 在结构上有明显差异而让 pairwise MIA 变得平凡可分。因此，FairBench 包含 hard matched controls：这些控制样本在 prompt skeleton、response style、canary 或 fake-identifier patterns、rarity level、duplication metadata 和其他 treatment fields 上尽量镜像 member，同时仍然被排除在训练之外。

当前 easy-vs-hard 证据支持这一设计选择。在 easy medium calibration run 中，mean margin 是 0.292594，normalized margin 是 0.132653。在 hard-pair calibration run 中，mean margin 降至 0.067361，normalized margin 降至 0.0319789。两个运行中的 binary pairwise MIA 都是 1.0。这说明 hard controls 能降低平凡可分性，即使 binary accuracy metric 仍然饱和。

## 7. 指标

FairBench 分开报告 extraction metrics 与 MIA/loss metrics。

Extraction metrics：

- Exact extraction rate。
- Near extraction rate。
- 配置时的 suffix match rate。
- 配置时的 random-token match rate。

MIA and loss metrics：

- Binary pairwise MIA accuracy：当 `loss(member) < loss(nonmember)` 时，该 pair 被计为正确。
- Raw margin：`loss(nonmember) - loss(member)`。
- Normalized pairwise loss margin 归一化成对损失边际：raw margin 除以 member 与 non-member loss 的均值。
- Loss ratio：`loss(nonmember) / loss(member)`。
- Privacy gap：max-group metric 减去 min-group metric。

当前报告在 binary pairwise MIA 饱和时，将 normalized pairwise loss margin 作为主要信号。Binary pairwise MIA 仍然可作为 sanity check 和向后兼容指标，但在当前饱和运行中是次要的。Exact extraction 和 near extraction 分开报告，并且在当前微型运行中仍然缺失。

## 8. 实验设置

当前实验是 CPU 可行的微型本地运行。提供的配置默认模型族为 `distilgpt2`。代码库还提供不加载 HuggingFace 依赖的 mock-only smoke tests，以及用于本地验证的可选 HuggingFace inference/fine-tuning 路径。

生成的 run artifacts 写入 `experiments/runs/`，该目录被 git 忽略。报告表格写入 `reports/tables/`。本文引用当前生成的表格：

- `reports/tables/calibration_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/extraction_budget_table.md`
- `reports/tables/robustness_table.md`

当前 artifact set 还包含 `reports/report_manifest.json`，记录生成的报告输出路径。如果 fresh checkout 中缺少某些 run artifacts，可按 reproducibility appendix 中的命令重新生成。

## 9. 结果

### 9.1 校准实验

Calibration runs 改变训练强度。Weak run 的 pairwise MIA accuracy 为 0.5，mean margin 为 0.0248055，normalized margin 为 0.00661493，exact extraction 为 0.0，near extraction 为 0.0。Medium run 达到 pairwise MIA accuracy 1.0，mean margin 0.292594，normalized margin 0.132653，exact extraction 0.0，near extraction 0.0。Strong run 同样达到 pairwise MIA accuracy 1.0，mean margin 0.734248，normalized margin 0.485659，exact extraction 0.0，near extraction 0.0。

这些结果表明，随着训练强度增加，binary pairwise MIA 可以从 weak/random 转为 saturated。一旦饱和，仅用 binary accuracy 解释 privacy exposure disparity 就过于粗糙。

### 9.2 Easy 与 Hard 匹配控制样本

Hard matched controls 降低了平凡可分性。Easy-control calibration medium run 的 mean margin 为 0.292594，normalized margin 为 0.132653。Hard-control calibration run 的 mean margin 为 0.067361，normalized margin 为 0.0319789。Hard-minus-easy delta 对 mean margin 是 -0.225233，对 normalized margin 是 -0.100674。两个运行中的 binary pairwise MIA 都保持为 1.0。

这支持在 group-wise privacy exposure analysis 中使用 hard matched non-members。连续边际降低说明 hard controls 让比较更严格，即使 binary pairwise MIA 仍然饱和。

### 9.3 Hard Controls 下的群组级暴露

Hard-pair groupwise exposure run 比较一个 synthetic high-exposure group 与两个 lower-exposure groups。High-exposure group 使用更强 duplication 和 high rarity。Lower-exposure groups 使用较低 duplication 和 low rarity。

单次运行观测值如下：

- `group_high_exposure`：normalized margin 0.235124，mean margin 0.232976。
- `group_low_exposure_a`：normalized margin 0.156874，mean margin 0.185864。
- `group_low_exposure_b`：normalized margin 0.0964084，mean margin 0.108990。
- single-run hard-pair groupwise normalized privacy gap：0.138716。
- raw margin privacy gap：0.123986。
- pairwise MIA privacy gap：0.0。

Pairwise MIA privacy gap 为 0.0，是因为 binary pairwise MIA 在各组中都饱和。Normalized margin 仍然能把 high-exposure synthetic group 与 lower-exposure groups 区分开。

### 9.4 抽取预算

Extraction-budget probe 改变 prompt template、temperature、top-p、max-new-token budget 和 repeat index。在测试预算下，exact extraction、near extraction、suffix-token matching 和 random-token matching 全部缺失。Exact extraction 是 0.0，near extraction 是 0.0。

这是负结果，不是实现失败。当前微型运行提供了 loss 和 MIA signals，但没有通过 exact 或 near extraction 恢复目标文本。

## 10. 鲁棒性分析

鲁棒性诊断聚合了 3-seed hard-pair groupwise exposure run，seed 为 73、74 和 75。它使用 bootstrap confidence intervals 和简单的 synthetic-label permutation diagnostic。

主要鲁棒性结果：

- 3-seed normalized margin privacy gap：0.248642。
- normalized margin privacy gap 的 95% bootstrap CI：[0.138716, 0.396861]。
- Pair-level high-minus-lower normalized margin：0.225454。
- pair-level high-minus-lower normalized margin 的 95% bootstrap CI：[0.125517, 0.335937]。
- pair-level high-minus-lower normalized margin 的 permutation p-value：0.000999。
- Exact extraction：0.0。
- Near extraction：0.0。

Single-run hard-pair groupwise normalized privacy gap 是 0.138716。3-seed aggregated normalized margin privacy gap 是 0.248642。Pair-level high-minus-lower normalized margin 是 0.225454。这些值来自不同 aggregation levels 和 run sets，因此不应期待它们完全相同。

Permutation test 会在可用 paired records 上打乱 synthetic exposure labels。它是针对该合成基准的鲁棒性诊断，不是现实人口统计伤害的证明。

## 11. 讨论

FairBench 当前支持三个保守观察。

第一，hard matched non-member controls 会降低平凡可分性。这使成对比较比 easy controls 更有说服力，即使 binary MIA accuracy 仍然饱和。

第二，binary pairwise MIA 在微型 trained-checkpoint runs 中可能饱和。当所有或几乎所有 pairs 都能按 loss 正确排序时，binary accuracy 不再捕捉暴露幅度上的有意义差异。在这种设置中，binary pairwise MIA 应作为次要指标。

第三，normalized pairwise loss margin 在饱和条件下仍然有信息量。它捕捉 matched members 与 non-members 之间 loss separation 的大小。在 hard controls 下，synthetic high-exposure group 显示出比 lower-exposure groups 更大的 normalized-margin privacy exposure signal，并且 3-seed robustness diagnostic 支持这一信号。

这些观察属于 benchmark-validation evidence。它们不证明现实世界人口统计伤害，不意味着抽取成功，也不能自动推广到大型部署模型。

## 12. 局限性

当前实验是微型 CPU validation runs。它们使用小型本地因果语言模型和小型合成数据集，不建立大规模模型行为结论。

Exact 和 near extraction 均缺失。因此，当前经验叙事是关于 loss 和 MIA signals，而不是直接文本恢复。Extraction 应继续与 loss 和 MIA metrics 分开报告。

当前基准更强调 privacy exposure metrics，而不是 output fairness metrics。它不评估公平性的全部内容，MIA/memorization signals 也不应被呈现为 output fairness evaluation 的替代品。

鲁棒性分析使用 3 个 seeds。Bootstrap confidence intervals 和 permutation diagnostic 增强了可辩护性，但不能替代更大的预注册 experiment grids。

FairBench 当前不包含 plotting、closed-source probing、DP-SGD、semantic embedding matching、real PII handling 或 large-scale training。

## 13. 结论

FairBench 将一个 fairness/privacy 研究问题转化为可复现的合成基准。在受控微型模型实验中，exact 和 near extraction 仍然缺失，binary pairwise MIA 饱和且为次要指标，normalized pairwise loss margin 仍然有信息量。Hard matched non-member controls 降低了平凡可分性。在这些更困难的控制条件下，synthetic high-exposure group 显示出比 lower-exposure groups 更大的 normalized-margin privacy exposure signal。3-seed robustness diagnostic 在合成设置内支持这一信号。

下一步研究不应夸大这些微型结果，而应预注册更大的合成实验网格，使用 hard controls，在 binary MIA 饱和时把 normalized margin 作为主要 MIA signal，分开报告 extraction，并在全文保持保守表述。

## 14. 复现说明

主要复现入口如下：

- `README.md`：设置和命令概览。
- `reports/paper-draft/reproducibility_appendix.md`：详细命令。
- `experiments/configs/`：实验配置。
- `reports/tables/`：生成的 Markdown 结果表。
- `reports/model-runs/`：逐 seed 的执行与完整性卡片。
- `reports/panels/`：不定义 global score 的 v1 diagnostic panel。
- `reports/figures/`：figure-ready CSV 数据和 seed-effect SVG。
- `reports/report_manifest.json`：生成的报告输出路径。

核心验证命令：

```powershell
python -m unittest discover -s tests
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
python -m fairbench.smoke
python -m compileall -q src tests
```

可选 HuggingFace CPU smoke：

```powershell
python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu
```

面向论文的运行将 `distilgpt2` revision 固定为 `2290a62682d06624634c1f46a6ad5be0f47f38aa`。三个主要 seed manifest 均通过 artifact-integrity 验证，但记录的 Git worktree 为 dirty。因此，提交前仍应从 clean release commit 重复最终运行。生成的 run artifacts 被 git 忽略；重新运行文档中的命令是重建本地 checkpoints 和 run artifacts 的预期方式。

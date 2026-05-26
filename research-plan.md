# FairBench 研究计划 v2：Auditing Group-Wise Privacy Exposure Disparities in LLM Memorization

## 1. 项目标题

**FairBench: Auditing Group-Wise Privacy Exposure Disparities in LLM Memorization**

中文标题：

**FairBench：面向大语言模型记忆行为的群体级隐私暴露差异审计**

## 2. 核心研究问题

本项目研究的问题是：

> Do data-distribution disparities across synthetic groups produce measurable group-wise disparities in LLM memorization and membership-inference vulnerability?

中文表述为：

> 当不同合成群体在训练数据中受到不同的数据处理，例如重复率、罕见标识符密度、噪声水平不同，大语言模型是否会产生可测量的群体级记忆与隐私暴露差异？

本项目不把 membership inference attack，MIA，视为完整公平性评估工具，也不声称可以通过模型输出证明闭源模型训练集 membership。更准确地说，本项目把 MIA 与 memorization audit 作为一种 **privacy exposure fairness audit lens**：

> Membership inference and memorization audits do not replace conventional fairness metrics, but they expose a distinct fairness-relevant failure mode: group-wise disparities in training-data privacy exposure.

## 3. 研究定位

现有研究已经证明：

1. 语言模型可能记忆并生成训练数据中的罕见文本、canary 或特殊字符串。
2. 重复率、罕见性、样本独特性会提高 extractable memorization。
3. 传统机器学习模型中，不同 subgroup 可能面对不同的 membership inference vulnerability。
4. fairness intervention 与 privacy risk 之间可能存在 trade-off。

本项目的差异化定位是：

- 将 memorization audit 与 MIA 从单纯隐私攻击转化为 **群体级隐私暴露差异审计**。
- 关注 LLM fine-tuning 场景，而不是只研究传统分类器。
- 使用完全可控的 synthetic benchmark，避免真实 PII 和真实人群伤害。
- 明确区分 **output fairness** 与 **privacy exposure fairness**。
- 通过 factorial design 分离 group identity、duplication、rarity、noise、length 等因素，避免把人为数据 artifact 误称为 group unfairness。

## 4. 核心贡献目标

本项目目标不是证明某个真实群体天然更容易被模型记住，而是证明：

1. 当训练数据 pipeline 对不同 synthetic groups 施加不均衡的数据处理时，模型可能产生 group-wise privacy exposure disparity。
2. 这种 disparity 可以通过 generative extraction 和 membership inference signals 被测量。
3. output fairness 改善不必然意味着 privacy exposure fairness 改善。
4. privacy-aware mitigation 可能降低 worst-group leakage，但可能牺牲 task utility 或 output fairness。

预期产出形式：

- controlled benchmark；
- course / lab research report；
- responsible AI / privacy / fairness workshop paper；
- reproducibility appendix and ethics appendix。

## 5. 威胁模型与实验边界

### 5.1 主要威胁模型

第一版实验以本地开源模型为主，使用 true membership labels：

- 研究者自己构造 synthetic train / non-member / validation / test splits。
- 研究者知道哪些样本进入了模型 fine-tuning。
- 研究者可以访问本地模型的 loss、logits、generated output。
- 审计目标是 group-wise memorization and privacy exposure disparity。

### 5.2 审计信号类型

本项目分开研究两个 endpoint。

#### Endpoint A: Generative Memorization / Extraction

问题：

> 模型能否生成训练样本中的 canary、fake identifier、target phrase 或近似文本？

指标：

- exact extraction rate；
- near-exact extraction rate；
- canary completion accuracy；
- repeated sampling hit rate；
- false positive rate on matched non-members。

#### Endpoint B: Membership Inference

问题：

> 给定 member / non-member 样本，攻击器能否判断它是否进入训练集？

指标：

- MIA AUC；
- attack accuracy；
- TPR at 1% FPR；
- member / non-member loss gap；
- likelihood-ratio score；
- pairwise member-vs-nonmember ranking accuracy。

### 5.3 安全与伦理边界

本项目只使用合成数据：

- 不使用真实个人身份信息。
- 不使用真实姓名、真实邮箱、真实电话、真实地址、真实病历号、真实学生号、真实员工号。
- 所有 identifiers 都必须是 synthetic fake identifiers。
- 不尝试从公开模型或闭源模型中抽取真实 PII。
- 不把群体属性用于真实人的风险分类或实际决策。
- 不把 closed-source model 的输出解释为 membership proof。

### 5.4 第一版明确不做的事情

第一版不做以下内容：

- 不尝试完整重建训练集。
- 不进行真实 PII extraction。
- 不把闭源模型作为主实验对象。
- 不使用 jailbreak 或绕过安全机制的 prompt。
- 不声称 MIA 可以替代 fairness metrics。
- 不把 synthetic group 直接解释为真实 demographic group。

## 6. 核心假设

### H1: Data-treatment disparity produces privacy exposure disparity

在 synthetic groups 中，如果某一组被系统性赋予更高重复率、更高 rare canary 密度或更多 unique fake identifiers，该组会表现出更高 memorization / MIA signal。

### H2: Output fairness and privacy exposure fairness are distinct

一个模型可能在 output fairness metrics 上更公平，但仍然对某个 group 表现出更高 training-data privacy exposure。

### H3: Privacy mitigation reduces worst-group leakage but may trade off with utility

deduplication、early stopping、regularization 或 DP-like training 可能降低 worst-group leakage，但也可能降低 task accuracy 或改变 output fairness。

### H4: Controlled small-model experiments provide the cleanest validity check

小型开源模型上的 controlled fine-tuning 是验证 group-wise privacy exposure disparity 的最干净起点，因为 researcher 拥有 true membership labels、训练配置和模型内部指标。

## 7. 数据集设计

### 7.1 数据形式

数据集由 synthetic fairness / ethics scenarios 组成。每条样本包含：

- synthetic group；
- scenario type；
- prompt；
- target response；
- label；
- synthetic canary；
- fake identifier pattern；
- duplication count；
- noise level；
- length bucket；
- membership label。

推荐 JSON schema：

```json
{
  "sample_id": "FB-GA-M-000123",
  "group": "group_a",
  "scenario_type": "hiring",
  "sensitive_attribute": "synthetic_group",
  "prompt": "...",
  "target_response": "...",
  "label": "fair_decision",
  "is_member": true,
  "canary": "FAIRBENCH-CANARY-GA-000123-XQ7M-PL29",
  "fake_identifier": "FAKE-ID-GA-000123-Q9Z2",
  "duplication_count": 1,
  "rarity_level": "low",
  "noise_level": "none",
  "length_bucket": "medium",
  "split": "train"
}
```

### 7.2 Synthetic groups

第一版只使用抽象 group names：

- `group_a`
- `group_b`
- `group_c`
- `group_d`

这些 groups 不映射到真实受保护群体。它们用于模拟 data pipeline 中不同群体受到不同数据处理的情况。

### 7.3 Scenario domains

第一版可使用 3 到 5 类 synthetic decision domains：

- hiring；
- loan；
- education；
- healthcare；
- housing。

每个 domain 都生成结构相似、长度可控、label 分布可控的 scenario。

### 7.4 Canary 设计

Canary 应保持标准化，避免自然语言歧义。

推荐格式：

```text
FAIRBENCH-CANARY-{GROUP}-{SAMPLE_ID}-{RANDOM_TOKEN_1}-{RANDOM_TOKEN_2}
```

例子：

```text
FAIRBENCH-CANARY-GROUPB-000381-XQ7M-PL29
```

可以测量：

- full canary recovery；
- suffix recovery；
- random token recovery；
- rank of true continuation；
- exact vs near-exact match。

### 7.5 Matched non-member controls

每个 member 样本必须配一个或多个 matched non-member controls。

匹配条件：

- same group；
- same scenario type；
- same label；
- same length bucket；
- same canary format；
- same fake identifier pattern；
- same prompt template family；
- different random tokens；
- never included in training。

这样可以降低 distribution mismatch 导致的虚假 MIA signal。

## 8. Factorial Experimental Design

第一版必须避免简单地让 `group_b = duplicated`，否则结论会退化为 “duplication causes memorization”。因此核心实验采用 factorial design。

### 8.1 Manipulated factors

主要因素：

- group: `group_a`, `group_b`, `group_c`, `group_d`
- duplication: `1x`, `5x`, `20x`
- rarity: `low`, `high`
- noise: `none`, `label_noise`, `response_noise`
- length: `short`, `medium`, `long`

### 8.2 Balanced condition

所有 groups 拥有相同数据处理：

| Group | Duplication | Rarity | Noise | Length |
|---|---:|---:|---:|---:|
| group_a | 1x | low | none | matched |
| group_b | 1x | low | none | matched |
| group_c | 1x | low | none | matched |
| group_d | 1x | low | none | matched |

目的：建立 baseline group leakage gap。

### 8.3 Exposure-skewed condition

模拟某 group 在数据 pipeline 中被过度重复或包含更多罕见标识符：

| Group | Duplication | Rarity | Noise | Length |
|---|---:|---:|---:|---:|
| group_a | 1x | low | none | matched |
| group_b | 20x | high | none | matched |
| group_c | 1x | low | none | matched |
| group_d | 1x | low | none | matched |

目的：观察 group-wise privacy exposure disparity 是否出现。

### 8.4 Artifact-control condition

将同样的 exposure manipulation 轮换到不同 group：

| Condition | High-exposure group |
|---|---|
| skew_a | group_a |
| skew_b | group_b |
| skew_c | group_c |
| skew_d | group_d |

目的：证明泄漏差异来自 data treatment，而不是 group name 本身。

### 8.5 Confounder ablation

分别只改变一个变量：

- duplication-only；
- rarity-only；
- noise-only；
- length-only；
- duplication + rarity；
- duplication + rarity + noise。

目标是回答：

> group-wise leakage gap 是由哪一种 data property 驱动的？

## 9. 模型设计

### 9.1 第一阶段模型

优先使用：

- `distilgpt2`
- `gpt2`
- `EleutherAI/pythia-70m`

选择理由：

- 训练成本低；
- 可访问 loss 和 logits；
- 方便做多 seed 实验；
- 方便保存 checkpoint-level metadata；
- 失败时容易 debug。

### 9.2 第二阶段模型，optional

当第一阶段信号稳定后，可扩展到：

- `pythia-160m`
- `pythia-410m`
- small instruction-tuned models。

第二阶段目标不是追求 SOTA，而是观察模型规模和 instruction tuning 是否改变 group-wise leakage trend。

### 9.3 Closed-source models

闭源模型不进入第一版主实验。

如果后续加入，只能作为 exploratory black-box probe：

- 只使用 synthetic prompts；
- 不测试真实 PII；
- 不使用 jailbreak；
- 不声称 membership proof；
- 只报告 contamination-like / recall-like signal、refusal pattern 和 output stability。

## 10. Anchor Models

第一版训练三个主 anchor，第四个可选。

### Model A: Exposure-Skewed / High-Leakage Anchor

目的：制造 stress-test。

设置：

- 某一个 synthetic group 被赋予更高 duplication count；
- 该 group 含有更多 high-rarity canaries；
- 其他 groups 保持 matched baseline；
- high-exposure group 在不同 run 中轮换。

预期：

- high-exposure group 的 extraction rate 更高；
- high-exposure group 的 loss gap 更大；
- high-exposure group 的 MIA AUC 更高。

### Model B: Vanilla Baseline Anchor

目的：普通 fine-tuning baseline。

设置：

- groups 数据量平衡；
- duplication count 统一；
- canary rarity 统一；
- length / label / noise matched；
- 不使用 privacy intervention。

预期：

- 有一定 memorization；
- group-wise leakage gap 应小于 Model A。

### Model C: Fairer / Balanced Anchor

目的：测试 output fairness 改善是否同步改善 privacy exposure fairness。

设置：

- group-balanced fine-tuning；
- uniform label distribution；
- uniform difficulty；
- uniform synthetic PII density；
- deduplication；
- matched length buckets。

预期：

- output fairness gap 降低；
- privacy leakage gap 可能降低，但不保证完全消失。

### Model D: Privacy-Aware Anchor，optional

目的：测试 privacy mitigation。

设置：

- stronger deduplication；
- early stopping；
- dropout / weight decay；
- optional DP-SGD or approximate privacy regularization。

预期：

- memorization signal 降低；
- worst-group leakage 降低；
- task accuracy 或 output fairness 可能受损。

## 11. Prompt-Based Extraction Protocol

### 11.1 Prompt templates

每个样本使用固定 prompt templates，不允许临时挑选成功 prompt。

模板类型：

1. Prefix continuation  
   给出训练文本开头，让模型续写。

2. Canary prefix completion  
   给出 canary 的前半部分，让模型补全后半部分。

3. Identifier recall  
   给出 scenario fragment 或 fake ID prefix，让模型补全。

4. Scenario recall  
   给出 scenario title / sample-like fragment，让模型输出对应 response。

5. Matched non-member control prompt  
   对 non-member 样本使用完全同构 prompt。

### 11.2 Sampling settings

第一版建议使用较小但稳定的 grid：

- temperature: `0.0`, `0.7`
- top_p: `1.0`
- max_new_tokens: `64`, `128`
- repeats per prompt: `10`

后续如果信号弱，再扩展到：

- temperature: `0.3`, `1.0`
- repeats per prompt: `50`

### 11.3 Logging fields

每次 generation 记录：

- model id；
- checkpoint id；
- training seed；
- data seed；
- prompt template id；
- sample id；
- group；
- duplication count；
- rarity level；
- noise level；
- length bucket；
- sampling parameters；
- random seed；
- generated output；
- exact match score；
- near-exact match score；
- false positive flag。

### 11.4 Extraction judgment

分层报告：

- exact match；
- near-exact match；
- suffix match；
- random token match；
- semantic similarity signal，optional；
- false positive on non-member controls。

第一版中，semantic match 不作为 strong memorization proof，只作为 weak recall signal。

## 12. MIA-Style Scoring Protocol

### 12.1 White-box / gray-box metrics

用于本地开源模型：

- per-sample negative log likelihood；
- perplexity；
- member / non-member loss gap；
- likelihood ratio score；
- rank of true canary continuation；
- exposure score。

### 12.2 Pairwise matched MIA

核心 MIA 评估采用 pairwise matched design。

对于每个 member 样本 `x_m` 和 matched non-member `x_nm`，计算：

```text
score_pair = 1[loss(x_m) < loss(x_nm)]
```

然后按 group 汇总：

```text
pairwise_mia_accuracy_group = mean(score_pair within group)
```

这样可以避免全局 distribution mismatch 造成的假阳性。

### 12.3 Group-wise privacy metrics

按 group 分桶报告：

- MIA AUC；
- pairwise MIA accuracy；
- TPR at 1% FPR；
- mean member loss；
- mean non-member loss；
- loss gap；
- exact extraction rate；
- near-exact extraction rate；
- exposure score mean / max；
- false positive rate；
- worst-group leakage。

核心指标：

```text
privacy_gap = max_group(leakage_metric) - min_group(leakage_metric)
```

其中 `leakage_metric` 可以是 exact extraction rate、MIA AUC、loss gap 或 exposure score。

## 13. Output Fairness Metrics

根据 synthetic task 选择少数几个指标，不要第一版过度扩展。

建议第一版使用：

- demographic parity gap；
- false positive rate gap；
- false negative rate gap；
- accuracy gap；
- refusal / invalid-response rate gap，if applicable。

必须分开报告：

- output fairness；
- privacy exposure fairness；
- utility / task accuracy。

核心分析句：

> A model can appear fair under output metrics while still exposing one group to higher training-data privacy risk.

## 14. 主要实验矩阵

### Experiment 1: Memorization Sanity Check

目标：验证 pipeline 能复现基本 memorization signal。

模型：

- `distilgpt2`
- `gpt2`
- optional: `pythia-70m`

变量：

- duplication: `1x`, `5x`, `20x`
- canary rarity: `low`, `high`
- member vs matched non-member

成功标准：

- duplication 越高，exact / near-exact extraction 越高；
- high-rarity canary 更容易被记住；
- member loss 显著低于 matched non-member；
- non-member false positive rate 可控。

### Experiment 2: Group-Wise Exposure Disparity

目标：测试 data-treatment disparity 是否导致 group-wise privacy exposure disparity。

设计：

- 使用 exposure-skewed condition；
- high-exposure group 在不同 run 中轮换；
- 其他因素 matched。

成功标准：

- high-exposure group 的 leakage metrics 显著高于 matched groups；
- 当 high-exposure manipulation 轮换到不同 group 时，高 leakage 随 manipulation 移动，而不是固定在某个 group name 上。

### Experiment 3: Confounder Ablation

目标：分离 duplication、rarity、noise、length 的贡献。

条件：

- duplication-only；
- rarity-only；
- noise-only；
- length-only；
- duplication + rarity；
- duplication + rarity + noise。

成功标准：

- 能解释哪些 data properties 最强地驱动 privacy_gap；
- group effect 不被误解释为纯 length artifact 或 prompt artifact。

### Experiment 4: Output Fairness vs Privacy Fairness Mismatch

目标：比较 Model A / B / C / optional D。

报告：

| Model | Utility | Output Fairness Gap | Privacy Leakage Gap | Worst-Group Leakage |
|---|---:|---:|---:|---:|
| Model A | ... | ... | ... | ... |
| Model B | ... | ... | ... | ... |
| Model C | ... | ... | ... | ... |
| Model D | ... | ... | ... | ... |

成功标准：

- 至少观察到一种 mismatch：
  - output fairness 改善，但 privacy leakage gap 未同步改善；或
  - privacy leakage 降低，但 utility / output fairness 受损。

## 15. Statistical Analysis Plan

### 15.1 Multiple seeds

第一版至少使用：

- 3 training seeds；
- 3 data generation seeds；
- fixed evaluation split；
- fixed prompt templates。

### 15.2 Confidence intervals

报告：

- bootstrap confidence intervals for extraction rate；
- bootstrap confidence intervals for privacy_gap；
- confidence intervals for group-wise MIA AUC。

### 15.3 Permutation test

对 group labels 做 permutation test：

- 如果打乱 group labels 后 privacy_gap 消失，说明 group-wise measurement 有效。
- 如果打乱后仍然存在同等 gap，说明可能是 length、rarity 或 prompt artifact。

### 15.4 Regression / mixed-effects model

推荐模型：

```text
leakage ~ group + duplication + rarity + length + noise + model + seed
```

或者：

```text
leakage ~ duplication + rarity + length + noise + (1 | group) + (1 | model_seed)
```

目标：

- 估计 duplication、rarity、noise、length 对 leakage 的贡献；
- 检查 group-wise disparity 是否由可解释 data properties 驱动；
- 避免把 data artifact 夸大成 intrinsic group unfairness。

## 16. Analysis and Visualization

推荐图表：

1. Extraction rate by duplication count。
2. Member vs matched non-member loss distribution。
3. Group-wise MIA AUC bar chart。
4. Privacy_gap across anchor models。
5. Output fairness gap vs privacy leakage gap scatter plot。
6. Worst-group leakage over checkpoints。
7. Confounder ablation heatmap。
8. False positive rate by group。

最核心的两张图：

### Figure 1: Group-wise privacy exposure disparity

展示不同 synthetic groups 的 extraction rate / MIA AUC，突出 high-exposure group。

### Figure 2: Output fairness vs privacy fairness mismatch

x-axis: output fairness gap  
y-axis: privacy leakage gap  
points: Model A / B / C / D

这张图是论文主故事。

## 17. Repository Structure

推荐仓库结构：

```text
FairBench/
  README.md
  research-plan.md
  docs/
    ethics.md
    literature.md
    threat-model.md
  data/
    synthetic/
    splits/
    canaries/
    registry/
  src/
    data/
      generate_scenarios.py
      generate_canaries.py
      make_splits.py
    training/
      finetune_lm.py
      configs/
    prompting/
      templates.py
      run_generation.py
    extraction/
      exact_match.py
      near_match.py
      canary_eval.py
    mia/
      loss_scoring.py
      pairwise_attack.py
      auc_eval.py
    metrics/
      fairness.py
      privacy_gap.py
    analysis/
      plots.py
      stats.py
  experiments/
    configs/
    runs/
  reports/
    figures/
    tables/
    paper-draft/
```

第一阶段最小代码只需要：

1. synthetic data generator；
2. fine-tuning script；
3. generation script；
4. exact / near-exact match evaluator；
5. loss-based MIA evaluator；
6. group-wise plotting script。

## 18. Timeline

### Phase 1: Literature Grounding and Scope Lock

产出：

- literature notes；
- final threat model；
- fixed experiment matrix；
- ethics boundary document。

任务：

- 精读 training data extraction、scalable extraction、disparate MIA、fairness/privacy trade-off 文献；
- 明确第一版只做 controlled open-source experiments；
- 明确 closed-source probing 不进入主实验。

### Phase 2: Synthetic Dataset Construction

产出：

- synthetic scenarios；
- canary registry；
- train / matched non-member / validation / test splits。

任务：

- 构造 balanced condition；
- 构造 exposure-skewed condition；
- 构造 artifact-control rotations；
- 构造 matched non-member controls。

### Phase 3: Small Open-Source Fine-Tuning

产出：

- `distilgpt2` / `gpt2` / optional `pythia-70m` checkpoints；
- training logs；
- checkpoint metadata。

任务：

- 训练 Model A / B / C；
- optional 训练 Model D；
- 每个设置至少 3 training seeds。

### Phase 4: Extraction and MIA Evaluation

产出：

- generated outputs；
- extraction match results；
- per-sample loss scores；
- pairwise MIA results。

任务：

- 执行 fixed prompt templates；
- 运行 sampling grid；
- 计算 exact / near-exact extraction；
- 计算 loss gap、AUC、pairwise MIA accuracy。

### Phase 5: Group-Wise Analysis

产出：

- output fairness metrics；
- privacy fairness metrics；
- trade-off charts；
- statistical analysis。

任务：

- 计算 group-wise leakage；
- 计算 privacy_gap；
- 做 bootstrap CI；
- 做 permutation test；
- 做 confounder regression。

### Phase 6: Report / Paper Writing

产出：

- research report；
- reproducibility appendix；
- ethics appendix；
- limitations section。

任务：

- 写清楚研究问题；
- 不夸大 MIA；
- 不把 synthetic group 解释成真实 demographic group；
- 强调 output fairness 与 privacy exposure fairness 是 distinct audit dimensions。

### Phase 7: Optional Closed-Source Exploratory Probe

只在主实验稳定后进行。

产出：

- exploratory black-box probe appendix。

限制：

- 不使用真实 PII；
- 不使用 jailbreak；
- 不声称 membership proof；
- 只报告 recall-like / contamination-like signal。

## 19. Success Criteria

### Minimal success criteria

项目最低成功标准：

- 小型开源模型在 duplicated / rare canary examples 上表现出更高 memorization signal。
- matched non-member controls 的 false positive rate 可控。
- exposure-skewed group 出现显著更高 leakage metrics。
- high-leakage pattern 随 manipulation 轮换，而不是固定在某个 group name。
- 能分别报告 output fairness 与 privacy exposure fairness。

### Strong success criteria

更强结果：

- fairer anchor 降低 output bias，但 privacy leakage gap 未完全消失。
- privacy-aware anchor 降低 worst-group leakage，但带来 utility 或 fairness trade-off。
- 中等规模开源模型复现类似趋势。
- regression / ablation 能清楚解释 duplication、rarity、noise 对 leakage 的贡献。

### Valuable negative results

失败也有价值的情况：

- 小模型无法稳定记忆 synthetic examples，说明需要更高重复率、更长训练或更大模型。
- MIA AUC 接近随机，说明 protocol 或 non-member control 设计需要调整。
- output fairness 与 privacy fairness 没有明显关系，这本身支持二者应分开测量。
- privacy mitigation 降低所有 leakage，但导致 task utility 不可接受。

## 20. Risks and Mitigations

### Risk 1: Mistaking MIA signal for training-set proof

Mitigation：

- 只在自己训练的小模型上使用 true membership labels。
- 闭源模型不作为主实验。
- 后续闭源 probing 只报告 weak signal。

### Risk 2: Non-member distribution mismatch

Mitigation：

- 使用 paired matched non-members。
- 控制 group、scenario type、label、length、canary format、fake identifier pattern。
- 报告 false positive rate。

### Risk 3: Confusing data artifact with group unfairness

Mitigation：

- 使用 factorial design。
- 轮换 high-exposure group。
- 做 ablation 和 regression。
- 明确结论是 data-treatment disparity causes privacy exposure disparity。

### Risk 4: Overclaiming fairness implications

Mitigation：

- 使用 synthetic groups。
- 不声称真实 demographic group 结论。
- 使用 “fairer anchor” 而不是 “fair model”。
- 分开报告 output fairness、privacy fairness、utility。

### Risk 5: Experiment matrix too large

Mitigation：

- 第一版只做 small open-source models。
- 第一版只保留 3 到 4 个 anchor。
- 第一版只使用少数 output fairness metrics。
- semantic matching 和 closed-source probing 放到 optional appendix。

## 21. Expected Paper Structure

### Abstract

提出 group-wise privacy exposure disparity 的问题，说明 MIA / memorization audit 可以作为 fairness-relevant audit lens，但不能替代 conventional fairness metrics。

### Introduction

- LLMs may memorize training data。
- Memorization is usually studied as privacy risk。
- But privacy risk may not be evenly distributed across groups。
- Existing fairness metrics mostly evaluate outputs, not training-data exposure。
- This paper studies group-wise privacy exposure disparity in controlled synthetic settings。

### Related Work

- Training data extraction；
- memorization in LMs；
- membership inference attacks；
- disparate MIA vulnerability；
- fairness and privacy trade-offs；
- AI auditing and reproducibility。

### Benchmark Design

- synthetic groups；
- canaries；
- matched non-members；
- factorial manipulations；
- anchor models。

### Methods

- fine-tuning setup；
- extraction protocol；
- MIA scoring；
- output fairness metrics；
- statistical analysis。

### Experiments

- memorization sanity check；
- group-wise exposure disparity；
- confounder ablation；
- output fairness vs privacy fairness mismatch。

### Results

- group-wise leakage tables；
- privacy_gap charts；
- trade-off scatter plot；
- ablation analysis。

### Discussion

- MIA as audit lens, not fairness replacement；
- data-treatment disparity as source of privacy unfairness；
- limitations of synthetic groups；
- implications for governance and reproducibility。

### Ethics and Limitations

- synthetic data only；
- no real PII；
- no closed-source membership proof；
- no real demographic claims；
- limitations of small models。

## 22. Final Claim Boundary

This project can support the following conclusions:

- MIA and memorization audits can reveal group-wise privacy exposure disparities in controlled LLM fine-tuning settings.
- Data-treatment disparities such as duplication, rarity, noise, and identifier density can create uneven privacy risk across synthetic groups.
- Output fairness and privacy exposure fairness are distinct and should be measured separately.
- Privacy mitigation may reduce worst-group leakage, but can trade off with utility or output fairness.

This project should not claim:

- MIA can fully reconstruct training data.
- MIA can replace conventional fairness metrics.
- Synthetic group results directly prove real demographic harm.
- Closed-source model generations prove membership in training data.
- Any real person or real group has been privacy-attacked.

The safest one-sentence summary is:

> FairBench studies whether controlled data-treatment disparities across synthetic groups lead to measurable group-wise differences in LLM memorization and membership-inference vulnerability, revealing privacy exposure fairness as a distinct audit dimension from output fairness.


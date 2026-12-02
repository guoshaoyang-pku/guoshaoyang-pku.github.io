# meta-model产品v1

> 周会演示稿 · 静态版。看一条真实链路：题卡 → 可执行结构 → 筛选候选 → 实训 → 保留赢家。

## 1. 体系架构：每一层管什么

| 层 | 它决定什么 | OpenTS 例子 |
|---|---|---|
| 范畴 | 实验的输入、输出契约 | 给定多变量历史窗口，输出未来 96 步 |
| 题卡 / 环境 | 具体数据、TRAIN / DEV 划分、指标、预算、运行入口 | ETTh1、历史窗口 512、DEV 均方误差 |
| CFG | 哪些算子和连接合法；把合法 JSON 编译成可执行 Python | 卷积、MLP、注意力和直通可以重组；这次确实改了分支 |
| Baseline | 已有配置可当**起点**；同协议实测可当**参照** | 本轮 H0 是仓库默认；H1–H3 是合法池抽取，不是贡献者基线或跨题冠军 |
| 元模型 | 用已有成绩预测哪些合法候选值得先训；不决定合法性，也不替代实测 | 本例使用 ExtraTrees，是 V1 的一种排序器 |

搜索起点和基线是两个角色：同一个模型可以同时担当两者。跨题只迁移配置或结构，不能搬成绩；同协议才能比较胜负。旧实验确实把 AQShunyi-h96 的历史冠军映射到 ETT 语法，但它不是本轮四路之一。

## 2. 演化演示：ETTh1，第 9 轮

- **生成**：H0 从自己的父代构造 48 个合法变体。四路开局共用本题 68 条历史实测分数，但分别保留自己的父代。
- **筛选**：只训练预测误差最低的 8 个。预测第 1 的实测为 **0.751176**，比父代差；预测第 8 的实测为 **0.676438**，是这批 8 个里唯一打败父代的候选。
- **更新**：替换一个专家，把「分块 → 时间 MLP → 特征 MLP → 特征 MLP → 时间卷积」改成「换一个分块方案后直接输出」。另外两个专家不动，内部算子 **8 → 4**。同型号 A100、同训练种子、同曝光，DEV MSE **0.691796 → 0.676438（−2.22%）**。

## 3. 技术细节：真跑哪些，怎么更新

每题预算 **4 × 8 × 128＝4,096 次实训**。每路用自己的实测最优更新父代；各路共享成绩，不共享父代。曲线只计已闭合轮的有效实测。

## 4. 指标：现在可以下什么结论

| 题目 | 已闭合评测（15:11–15:13 快照） | 默认起点 → 四路最佳 |
|---|---:|---:|
| ETTh1 | 800 / 4,096 | 0.735723 → **0.676438**（H0） |
| ETTm1 | 896 / 4,096 | 0.360427 → **0.352958**（H3，随机合法起点） |
| Weather | 704 / 4,096 | 0.427053 → **0.362810**（H0） |

**已跑通**：这三题有真实「编译、训练、评估、更新」闭环。**尚未证明**：比旧模板、强基线或 SOTA‑Alchemy 更强。历史参照数字不能和本轮直接判输赢；要锁住数据划分、归一化、种子、卡型和训练曝光再测。

### 四路搜索曲线
网页另有[四路演化回放](./#replay)，只显示实际替换父结构的步骤。

每题一张，每张横排 H0–H3。空心点是本路起点，虚线是默认起点成绩，实线是累计最低误差。

![ETTh1 的四路搜索曲线](assets/etth1-heads.png)

![ETTm1 的四路搜索曲线](assets/ettm1-heads.png)

![Weather 的四路搜索曲线](assets/weather-heads.png)

### 图中快照的最佳架构
以下是这一快照的最佳候选，不是耗尽 4,096 次后的最终结果。

#### ETTh1 · H0 第 9 轮 · DEV MSE 0.676438
保留复杂分支和恒等专家，新增分块直通。图只展开 JSON 里搜索到的专家；宿主内部未展开。
![ETTh1 最佳架构](assets/etth1.svg)
[原始 JSON](assets/etth1.json)

<details><summary>展开原始 JSON</summary>

```json
{
  "experts": [
    {
      "decompose": false,
      "nodes": [],
      "outputs": [
        [
          "s0"
        ]
      ],
      "views": [
        {
          "kind": "patch",
          "rank": 3
        }
      ]
    },
    {
      "decompose": false,
      "nodes": [
        {
          "inputs": [
            "s0"
          ],
          "op": "feature_mlp",
          "stream": 0
        },
        {
          "inputs": [
            "n0",
            "s0"
          ],
          "op": "temporal_cnn",
          "stream": 0
        },
        {
          "inputs": [
            "s0"
          ],
          "op": "feature_mlp",
          "stream": 0
        },
        {
          "inputs": [
            "n1",
            "n2"
          ],
          "op": "temporal_cnn",
          "stream": 0
        }
      ],
      "outputs": [
        [
          "n3"
        ]
      ],
      "views": [
        {
          "kind": "patch",
          "rank": 0
        }
      ]
    },
    {
      "kind": "identity"
    }
  ],
  "family": "duet"
}
```

</details>

#### ETTm1 · H3 第 13 轮 · DEV MSE 0.352958
时间卷积与时间 MLP 并联，再进入一个时间 MLP；其余两个专家为恒等。
![ETTm1 最佳架构](assets/ettm1.svg)
[原始 JSON](assets/ettm1.json)

<details><summary>展开原始 JSON</summary>

```json
{
  "experts": [
    {
      "decompose": false,
      "nodes": [
        {
          "inputs": [
            "s0"
          ],
          "op": "temporal_cnn",
          "stream": 0
        },
        {
          "inputs": [
            "s0"
          ],
          "op": "temporal_mlp",
          "stream": 0
        },
        {
          "inputs": [
            "n0",
            "n1"
          ],
          "op": "temporal_mlp",
          "stream": 0
        }
      ],
      "outputs": [
        [
          "n2"
        ]
      ],
      "views": [
        {
          "kind": "patch",
          "rank": 4
        }
      ]
    },
    {
      "kind": "identity"
    },
    {
      "kind": "identity"
    }
  ],
  "family": "duet"
}
```

</details>

#### Weather · H0 第 22 轮 · DEV MSE 0.362810
块长和步幅均为 96，宽度 32；三个配置位中只有中间的 linear 是有效算子。
![Weather 最佳架构](assets/weather.svg)
[原始 JSON](assets/weather.json)

<details><summary>展开原始 JSON</summary>

```json
{
  "dropout": 0,
  "ffn": 1,
  "head": "flatten",
  "layers": [
    {
      "op": "none"
    },
    {
      "op": "linear"
    },
    {
      "op": "none"
    }
  ],
  "norm": {
    "affine": false,
    "center": "none",
    "restore": true,
    "scale": false
  },
  "tokens": {
    "channel": "vt",
    "patch": 96,
    "pos": "learned",
    "stride": 96
  },
  "width": 32
}
```

</details>

## 5. 下一步：征集环境和元模型

- **提题的人交**：一个可跑环境、训练与验证划分、指标、预算，以及至少一个可复现的本题强基线。基线附配置和运行入口，不只贴论文分数。
- **做搜索的人交**：把「贡献者基线」「其他任务的结构」「随机合法配置」分成三组，在相同预算下比较。元模型再和纯随机比较，看需要多少次实训才能到同一分数。

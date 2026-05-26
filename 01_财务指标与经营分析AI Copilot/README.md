# 财务指标与经营分析 AI Copilot

这是一个面向腾讯财经线分析类岗位的 Streamlit 作品集项目，覆盖财务数据处理、经营指标看板、异常波动识别和 AI 辅助经营分析报告生成。

## 为什么适合财经线分析类岗位

项目将分析岗位常见工作流产品化：从月度业务财务数据出发，完成指标口径统一、业务线筛选、趋势拆解、成本费用分析、现金流观察、异常波动定位，并自动生成可下载的经营分析报告。它可以展示候选人对财务指标、经营分析逻辑、数据可视化和 AI 工具落地的综合能力。

## 功能截图占位说明

运行项目后可截取以下页面区域放入作品集：

- 首页核心指标卡片：展示收入、成本、毛利、毛利率、现金流和往来款指标。
- 经营图表区：展示月度收入趋势、业务线收入占比、成本费用结构、毛利率、现金流和应收应付变化。
- 异常波动识别表：展示环比变化超过 20% 的异常月份、指标、变化幅度和可能解释。
- AI 经营分析报告区：展示本地模板或 OpenAI API 生成的结构化经营分析文字。

## 本地运行方法

```bash
pip install -r requirements.txt
streamlit run app.py
```

如需启用 OpenAI API 生成更自然的分析报告，请在本地环境变量中设置 `OPENAI_API_KEY`，不要把 Key 写入代码。

Windows PowerShell 示例：

```powershell
$env:OPENAI_API_KEY="你的 API Key"
streamlit run app.py
```

可选设置模型：

```powershell
$env:OPENAI_MODEL="gpt-4.1-mini"
```

## 数据字段说明

| 字段 | 含义 |
| --- | --- |
| month | 月份 |
| business_line | 业务线，如游戏、广告、金融科技、云服务、内容业务 |
| revenue | 收入 |
| cost | 成本 |
| sales_expense | 销售费用 |
| admin_expense | 管理费用 |
| rd_expense | 研发费用 |
| cash_inflow | 现金流入 |
| cash_outflow | 现金流出 |
| ar | 应收账款 |
| ap | 应付账款 |
| customer_count | 客户数 |
| order_count | 订单数 |

## 指标公式说明

- 毛利润 = `revenue - cost`
- 毛利率 = `毛利润 / revenue`
- 总费用 = `sales_expense + admin_expense + rd_expense`
- 费用率 = `总费用 / revenue`
- 净经营现金流 = `cash_inflow - cash_outflow`
- 客单价 = `revenue / order_count`
- 单客户收入 = `revenue / customer_count`
- 异常波动 = 收入、成本、费用、毛利率、现金流的月度环比变化绝对值超过 20%

## 项目结构

```text
.
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── sample_finance_data.csv
└── utils/
    ├── __init__.py
    ├── charts.py
    ├── finance_metrics.py
    └── report_generator.py
```

## 后续可扩展方向

- 接入真实 Excel 或数据库数据源，支持多表合并和自动口径校验。
- 增加业务线下钻、客户分层、项目维度归因和预算完成率分析。
- 增加同比分析、滚动预测、利润桥和现金流桥。
- 将异常检测升级为统计模型或机器学习模型。
- 增加报告导出为 Word、PDF 或 PPT 的能力。
- 增加权限控制和指标口径配置页面，适配团队协作场景。

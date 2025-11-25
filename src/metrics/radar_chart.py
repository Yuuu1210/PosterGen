import os  # 引入 os 模块来处理文件路径

import matplotlib.pyplot as plt
import numpy as np

# --- 1. 数据准备 ---
# 各个指标（雷达图的轴），顺序与原图保持一致
categories = [
    'Logical Coherence', 'Structural Adherence', 'Narrative Completeness'
]
N = len(categories)

# 各个模型在不同指标上的得分
# 注意：数据的顺序必须与 categories 的顺序严格对应
# Logical Coherence, Structural Adherence, Narrative Completeness
ad_rag = [1.9912, 2.4088, 2.0257]
nd_rag = [2.3646, 2.6159, 2.2920]

# --- 2. 计算每个数据点在雷达图上的角度 ---
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # 闭合图形


# --- 3. 准备绘图数据，将每个列表的第一个值附加到末尾 ---
def close_loop(values):
    return values + values[:1]


ad_rag_closed = close_loop(ad_rag)
nd_rag_closed = close_loop(nd_rag)

# --- 4. 绘图 ---
# 设置画布大小和极坐标投影
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

# 设置颜色
color_ad = '#EA4335'  # Google Red for line
color_nd = '#34A853'  # Google Green for line

# 绘制 ND-RAG 的数据 (先绘制外层图形)
ax.plot(angles,
        nd_rag_closed,
        color=color_nd,
        linewidth=3,
        linestyle='solid',
        marker='o',
        markersize=8,
        label='ND-RAG')
# 仅填充外层图形，以匹配目标图片的视觉效果
ax.fill(angles, nd_rag_closed, color=color_nd, alpha=0.2)

# 绘制 AD-RAG 的数据 (后绘制内层图形)
ax.plot(angles,
        ad_rag_closed,
        color=color_ad,
        linewidth=3,
        linestyle='solid',
        marker='o',
        markersize=8,
        label='AD-RAG')
# 注意：为了匹配目标图片，我们不再对内层图形进行独立填充
# 因为它已经被外层图形的填充覆盖了

# --- 5. 美化图表 ---
# ======================== 核心修改点 ========================
# 设置Y轴（径向轴）的范围和标签
# 将上限从 3.0 提高到 4.0，以容纳所有数据点
ax.set_ylim(0, 4.0)
# 相应地更新刻度线，使其分布均匀
ax.set_yticks([1, 2, 3, 4])
# ==========================================================
ax.set_yticklabels([])  # 隐藏 '1.0', '2.0', '3.0', '4.0' 标签

# 隐藏最中心的 "0" 标签
ax.set_rlabel_position(0)

# 设置X轴（角度轴）的标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=20, fontweight='bold')

# 使用 tick_params 控制标签与轴的距离
ax.tick_params(axis='x', pad=40)

# 移除默认的黑色圆形边框
ax.spines['polar'].set_visible(False)

# 添加图例，并将其放置在图表外部
ax.legend(loc='upper right',
          bbox_to_anchor=(1.15, 1.1),
          fontsize=20,
          frameon=False)

# 显示网格线
ax.grid(color='grey', linestyle='--', linewidth=1)

# 在图表下方添加数据集名称
fig.text(0.5,
         0.05,
         'BioASQ',
         ha='center',
         va='center',
         fontsize=22,
         fontweight='bold')

# 调整布局，确保所有元素都能完整显示
plt.tight_layout(pad=3.0)

# --- 6. 保存图表 ---
output_file = './manuscript/narrative_score_bioasq.pdf'

# 确保输出目录存在
output_dir = os.path.dirname(output_file)
if output_dir and not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"创建目录: {output_dir}")

plt.savefig(output_file, dpi=300, bbox_inches='tight')

# 添加一个打印输出来确认保存成功
print(f"图表已成功保存到: {output_file}")

# plt.show() # 如果你只是想保存文件，可以注释掉这行# plt.show() # 如果你只是想保存文件，可以注释掉这行

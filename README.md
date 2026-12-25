# 衡准 / HengZhun — Embodied-AI dataset pre-check (YD/T 6771-2026)

衡准（溯元见理 / Suyuan Jianli）对具身智能数据集做交付前预检，交付**问题清单 + 证据 + 修复建议**。

YD/T 6771-2026《人工智能 关键基础技术 具身智能数据集质量要求及评价方法》是工业和信息化部发布的推荐性通信行业标准，2026-11-01 实施。本项目把可量化的检查项对应到其中四个维度：多模态时序同步一致性、帧/关节数据完整性、轨迹真实性与静止异常、LeRobot 格式易用性。**本项目不是标准符合性评价或认证，报告不具有法定证明效力。**

## 样例报告

- [YD_T_6771_2026_Sample_QC_Report.md](YD_T_6771_2026_Sample_QC_Report.md)（PDF：YD_T_6771_2026_Sample_QC_Report.pdf）
- 汇总图：![summary](hengzhun_qc_summary.png)

样例使用两个公开数据集，2026-12-25 重新下载并复跑：

| 数据集 | 条数 / 帧数 | 主要发现 |
| --- | --- | --- |
| lerobot/pusht | 206 / 25,650 | next.done 在每条 episode 最后两帧都为 True（末帧之外 206 处）；next.success 25,650 帧全为 False；声明体积 100/500 MB，实际 0.67/6.89 MB；robot_type = "unknown" |
| lerobot/aloha_static_cups_open | 50 / 20,000 | 4 路相机帧数与分段全部对齐；next.done 正常；无 next.success / next.reward 字段；声明数据体积 100 MB，实际 0.94 MB |

两个数据集在时序同步和帧/关节完整性上均未发现问题。

## 运行

```bash
python -m venv .venv && .venv/bin/pip install pyarrow pandas numpy
# 需要 ffmpeg/ffprobe
.venv/bin/python hz_qc.py <LeRobot_v3_数据集目录> results/out.json
```

## ¥299 样例预检体验

100 条轨迹预检报告，24 小时内交付。淘宝搜索店铺「溯元见理」，或邮件联系 lzatzq@gmail.com。

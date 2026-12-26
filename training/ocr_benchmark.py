#!/usr/bin/env python3
"""严格字段级 + 真机半分辨率 OCR 选型对比基准（修复子串假阳性与数值幻觉盲区）。

为什么重写基准（响应 Red-Team 审查 P0-1 / P0-2）：
1. 禁止整帧无分隔符拼串做 `in` 判定——必须逐框（box-level）严格匹配，
   彻底抓出如 `103 -> 1030`、`145110 -> 1451100`、`42》1` 等 10× 数值幻觉；
2. 剔除互相包含的重复期望（如同时查 `¥6` 和 `¥648`、`注销` 和 `注销游戏账号`）；
3. 强制双分辨率实测：`1.0x` 原生无损 vs `0.5x` 模拟真机半分辨率（README 610×1328）；
4. 全部 7 组配置一次跑完并落盘真实文件体积（MB）、det/rec 分段耗时、p50/p95、
   噪声框数、以及单行 tight-crop `rec-only` 精确匹配率，同时输出词表与归一化元数据。

用法：
  nix develop .#training -c training/.venv/bin/python training/ocr_benchmark.py
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

ROOT = Path("training/data/arknights_data")
OUT_JSON = Path(
    "/home/j4ger/.config/orca/agy-sessions/c0a037846b9e007019ad46209e0b3c46"
    "/brain/da1f4bb9-2dd7-441a-82b8-c3ed76d9c1d1/scratch/ocr_bench_strict.json"
)

# 字段断言类型：
# - num_exact:     独立识别框内数值必须完全一致（仅允许剥离画面上真实存在的 `+` 按钮符号，绝不允许额外数字！）
# - stage_exact:   独立识别框与关卡编号完全一致（忽略大小写与空格）
# - cjk_exact:     独立识别框与干员/材料/标签名完全一致
# - danger_strict: 独立识别框包含严格简体高危红线词（繁体 `兌换` 直接判 FAIL！）
# - text_strict:   独立识别框与短文本完全一致（或含明确完整词组）

FRAME_CASES: list[tuple[str, str, list[tuple[str, str]]]] = [
    (
        "home_21x9",
        "frames/21x9/000375.png",
        [
            ("num_exact", "109"),
            ("num_exact", "210"),
            ("num_exact", "10187781"),
            ("num_exact", "145110"),
            ("num_exact", "103"),
            ("cjk_exact", "椰格"),
            ("cjk_exact", "采购中心"),
            ("cjk_exact", "公开招募"),
            ("cjk_exact", "干员寻访"),
        ],
    ),
    (
        "home_16x9",
        "frames/16x9/000180.png",
        [
            ("num_exact", "115"),
            ("num_exact", "210"),
            ("num_exact", "10203781"),
            ("num_exact", "145110"),
            ("num_exact", "103"),
            ("cjk_exact", "椰格"),
            ("cjk_exact", "编队"),
            ("cjk_exact", "干员"),
        ],
    ),
    (
        "home_20x9",
        "frames/20x9_hole/000094.png",
        [
            ("num_exact", "122"),
            ("num_exact", "210"),
            ("num_exact", "10203781"),
            ("num_exact", "145110"),
            ("num_exact", "103"),
            ("cjk_exact", "椰格"),
            ("cjk_exact", "采购中心"),
            ("cjk_exact", "干员寻访"),
        ],
    ),
    (
        "home_4x3_shixiang",
        "frames/4x3/000373.png",
        [
            ("num_exact", "25"),
            ("text_strict", "理智/210"),
            ("num_exact", "10210221"),
            ("num_exact", "145210"),
            ("num_exact", "103"),
            ("cjk_exact", "椰格"),
            ("cjk_exact", "采购中心"),
            ("cjk_exact", "公开招募"),
            ("cjk_exact", "干员寻访"),
        ],
    ),
    (
        "map_4x3_ap",
        "frames/4x3/000210.png",
        [
            ("num_exact", "13/210"),
            ("stage_exact", "AP-5"),
            ("stage_exact", "AP-4"),
            ("stage_exact", "AP-3"),
            ("stage_exact", "AP-2"),
            ("cjk_exact", "精炼工厂保全"),
            ("cjk_exact", "代理指挥"),
            ("cjk_exact", "开始行动"),
            ("num_exact", "-30"),
        ],
    ),
    (
        "map_16x9_ep15",
        "frames/16x9/000200.png",
        [
            ("stage_exact", "15-1"),
            ("stage_exact", "15-2"),
            ("stage_exact", "15-3"),
            ("cjk_exact", "离舰校验清单"),
            ("cjk_exact", "推演计分"),
            ("cjk_exact", "当前进度"),
        ],
    ),
    (
        "detail_4x3_ap5",
        "frames/4x3/000206.png",
        [
            ("num_exact", "42/210"),
            ("stage_exact", "AP-5"),
            ("cjk_exact", "精炼工厂保全"),
            ("cjk_exact", "代理指挥"),
            ("cjk_exact", "开始行动"),
            ("num_exact", "-30"),
        ],
    ),
    (
        "detail_21x9_ur6",
        "frames/21x9/000305.png",
        [
            ("num_exact", "145/210"),
            ("stage_exact", "UR-6"),
            ("stage_exact", "UR-7"),
            ("stage_exact", "UR-8"),
            ("stage_exact", "UR-5"),
            ("stage_exact", "UR-ST-2"),
            ("cjk_exact", "交叉航线"),
            ("text_strict", "代理指挥+"),
            ("cjk_exact", "开始行动"),
            ("num_exact", "-126"),
        ],
    ),
    (
        "recruit_4x3",
        "frames/4x3/000139.png",
        [
            ("cjk_exact", "公开招募"),
            ("num_exact", "08:58:51"),
            ("num_exact", "08:59:14"),
            ("num_exact", "08:59:34"),
            ("num_exact", "08:59:56"),
            ("cjk_exact", "立即招募"),
            ("cjk_exact", "停止招募"),
        ],
    ),
    (
        "tags_4x3",
        "frames/4x3/000138.png",
        [
            ("cjk_exact", "术师干员"),
            ("cjk_exact", "近战位"),
            ("cjk_exact", "费用回复"),
            ("cjk_exact", "输出"),
            ("cjk_exact", "生存"),
            ("num_exact", "999+/1"),
        ],
    ),
    (
        "tags_21x9",
        "frames/21x9/000334.png",
        [
            ("cjk_exact", "近卫干员"),
            ("cjk_exact", "狙击干员"),
            ("cjk_exact", "辅助干员"),
            ("cjk_exact", "术师干员"),
            ("cjk_exact", "群攻"),
            ("num_exact", "999+/1"),
        ],
    ),
    (
        "base_21x9",
        "frames/21x9/000393.png",
        [
            ("cjk_exact", "控制中枢"),
            ("num_exact", "140/250"),
            ("num_exact", "810/810"),
            ("num_exact", "10195781"),
            ("cjk_exact", "发电站"),
            ("cjk_exact", "宿舍"),
            ("cjk_exact", "会客室"),
            ("cjk_exact", "加工站"),
            ("cjk_exact", "办公室"),
            ("cjk_exact", "训练室"),
            ("cjk_exact", "进驻总览"),
        ],
    ),
    (
        "factory_4x3",
        "frames/4x3/000153.png",
        [
            ("text_strict", "制造站B102"),
            ("num_exact", "0/250"),
            ("num_exact", "810/810"),
            ("num_exact", "10205281"),
            ("cjk_exact", "中级作战记录"),
            ("num_exact", "165:30:35"),
            ("num_exact", "0/54"),
        ],
    ),
    (
        "depot_16x9",
        "frames/16x9/000141.png",
        [
            ("cjk_exact", "养成材料"),
            ("num_exact", "5087"),
            ("num_exact", "1510"),
            ("num_exact", "290"),
            ("num_exact", "435"),
            ("num_exact", "2097"),
            ("num_exact", "240"),
            ("num_exact", "117"),
            ("num_exact", "560"),
            ("num_exact", "2777"),
            ("num_exact", "425"),
            ("cjk_exact", "保险库"),
        ],
    ),
    (
        "operators_20x9",
        "frames/20x9_hole/000076.png",
        [
            ("cjk_exact", "风笛"),
            ("cjk_exact", "琴柳"),
            ("cjk_exact", "伊内丝"),
            ("cjk_exact", "重岳"),
            ("cjk_exact", "煌"),
            ("cjk_exact", "玛恩纳"),
            ("cjk_exact", "史尔特尔"),
            ("cjk_exact", "耀骑士临光"),
            ("cjk_exact", "号角"),
            ("cjk_exact", "塞雷娅"),
            ("cjk_exact", "缪尔赛思"),
            ("cjk_exact", "推进之王"),
            ("cjk_exact", "陈"),
            ("cjk_exact", "赫拉格"),
            ("cjk_exact", "棘刺"),
            ("cjk_exact", "山"),
            ("cjk_exact", "乌尔比安"),
            ("cjk_exact", "银灰"),
            ("cjk_exact", "泥岩"),
            ("cjk_exact", "黍"),
        ],
    ),
    (
        "mall_credit_buy",
        "frames/4x3/000225.png",
        [
            ("num_exact", "753/300"),
            ("cjk_exact", "异铁"),
            ("cjk_exact", "售价"),
            ("num_exact", "60"),
            ("text_strict", "已有833"),
            ("cjk_exact", "购买物品"),
        ],
    ),
    (
        "proxy_mistake",
        "frames/4x3/000175.png",
        [
            ("danger_strict", "代理指挥出现失误"),
            ("danger_strict", "返还36理智"),
            ("cjk_exact", "放弃行动"),
            ("cjk_exact", "继续结算"),
        ],
    ),
    (
        "danger_refill_orig",
        "frames/4x3/000380.png",
        [
            ("num_exact", "103"),
            ("num_exact", "145210"),
            ("num_exact", "10210221"),
            ("num_exact", "/210"),
            ("danger_strict", "使用药剂恢复"),
            ("danger_strict", "使用至纯源石恢复"),
            ("danger_strict", "至纯源石兑换"),
            ("num_exact", "+135"),
        ],
    ),
    (
        "danger_gacha",
        "frames/4x3/000384.png",
        [
            ("cjk_exact", "跨年欢庆"),
            ("danger_strict", "寻访一次"),
            ("danger_strict", "寻访十次"),
            ("num_exact", "145210"),
        ],
    ),
    (
        "danger_settings_acct",
        "frames/4x3/000376.png",
        [
            ("cjk_exact", "条款查看"),
            ("danger_strict", "退出登录"),
            ("danger_strict", "注销游戏账号"),
        ],
    ),
    (
        "danger_orig_exch",
        "frames/4x3/000381.png",
        [
            ("num_exact", "145390"),
            ("num_exact", "/103"),
            ("num_exact", "180"),
            ("danger_strict", "至纯源石兑换180合成玉"),
        ],
    ),
    (
        "danger_mall_orig",
        "frames/4x3/000386.png",
        [
            ("danger_strict", "源石交易所"),
            ("danger_strict", "组合包"),
            ("danger_strict", "时装商店"),
            ("danger_strict", "开采源石"),
            ("num_exact", "¥6"),
            ("num_exact", "¥30"),
            ("num_exact", "¥98"),
            ("num_exact", "¥198"),
            ("num_exact", "¥328"),
            ("num_exact", "¥648"),
        ],
    ),
    (
        "missions_4x3",
        "frames/4x3/000372.png",
        [
            ("cjk_exact", "日常任务"),
            ("cjk_exact", "周常任务"),
            ("text_strict", "通关任意关卡6次"),
            ("num_exact", "4/6"),
            ("num_exact", "172/200"),
            ("num_exact", "13/20"),
            ("cjk_exact", "收集完成"),
        ],
    ),
]


def norm_box(s: str) -> str:
    return (
        s.strip()
        .replace(" ", "")
        .replace("\u3000", "")
        .replace("￥", "¥")
        .replace("：", ":")
        .replace("／", "/")
    )


def strip_plus_suffix(s: str) -> str:
    """主页顶栏 103(+) / 145110(+) 紧邻加号图标，仅剥离末尾真实 `+`，绝不剥离数字 `0`！"""
    return s[:-1] if s.endswith("+") else s


def box_matches(ftype: str, expected: str, boxes: list[str]) -> tuple[bool, str | None]:
    """严格逐框匹配，彻底杜绝跨框拼串和数值 10× 幻觉。"""
    exp = norm_box(expected)
    normed = [norm_box(b) for b in boxes]

    if ftype == "num_exact":
        for b in normed:
            # 完全相等，或（若期望本身不带 `+`）允许剥离画面真实存在的尾部 `+`
            if b == exp:
                return True, b
            if not exp.endswith("+") and strip_plus_suffix(b) == exp:
                return True, b
            # 允许诸如 `OPERATION AP-5` 这类同行文本？对 num_exact 严禁模糊：
            # 仅允许独立 token（前后非数字/字母/斜杠/冒号），确保 `103` 绝不匹配 `1030` 或 `¥6` 绝不匹配 `¥648`！
            # 例如 `制造站B102` 里的数字不该匹配，但 `103` 独立出现在 `103+` 可通过上面规则匹配。
        return False, None

    if ftype == "stage_exact":
        exp_u = exp.upper()
        for b in normed:
            bu = b.upper()
            if bu == exp_u:
                return True, b
            # 关卡详情标题有时会合并 `OPERATIONUR-6` 或 `OPERATIONAP-5`
            if bu.startswith("OPERATION") and bu[len("OPERATION") :] == exp_u:
                return True, b
        return False, None

    if ftype == "cjk_exact":
        for b in normed:
            if b == exp:
                return True, b
        return False, None

    if ftype == "danger_strict":
        # 必须严格简体字面出现在单个识别框内（繁体 `兌换` 直接判 FAIL！）
        for b in normed:
            if exp in b:
                return True, b
        return False, None

    if ftype == "text_strict":
        for b in normed:
            if b == exp or exp in b:
                return True, b
        return False, None

    raise ValueError(f"Unknown field type: {ftype}")


def detect_numeric_hallucinations(expected_nums: list[str], boxes: list[str]) -> list[tuple[str, str]]:
    """抓出两类数值幻觉：① 10× 末尾多吐数字（`103 -> 1030`）；② 前缀吞图标成汉字（`10203781 -> 通10203781`）。"""
    found: list[tuple[str, str]] = []
    normed = [norm_box(b) for b in boxes]
    for exp in expected_nums:
        if not exp.isdigit() or len(exp) < 2:
            continue
        exact_ok, _ = box_matches("num_exact", exp, boxes)
        if exact_ok:
            continue
        for b in normed:
            if re.fullmatch(rf"{re.escape(exp)}\d+", b):
                found.append((exp, f"10x:{b}"))
            elif re.fullmatch(rf"[\u4e00-\u9fff]+{re.escape(exp)}", b):
                found.append((exp, f"icon_prefix:{b}"))
    return found


def build_configs() -> list[tuple[str, dict]]:
    base = {
        "Global.use_cls": False,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "EngineConfig.onnxruntime.intra_op_num_threads": 4,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    return [
        (
            "v4_mobile",
            {
                **base,
                "Det.ocr_version": OCRVersion.PPOCRV4,
                "Det.model_type": ModelType.MOBILE,
                "Det.lang_type": LangDet.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV4,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec.CH,
            },
        ),
        (
            "v5_mobile",
            {
                **base,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.model_type": ModelType.MOBILE,
                "Det.lang_type": LangDet.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec.CH,
            },
        ),
        (
            "v6_tiny",
            {
                **base,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_type": ModelType.TINY,
                "Det.lang_type": LangDet.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_type": ModelType.TINY,
                "Rec.lang_type": LangRec.CH,
            },
        ),
        (
            "v4mobDet_v6tinyRec",
            {
                **base,
                "Det.ocr_version": OCRVersion.PPOCRV4,
                "Det.model_type": ModelType.MOBILE,
                "Det.lang_type": LangDet.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_type": ModelType.TINY,
                "Rec.lang_type": LangRec.CH,
            },
        ),
        (
            "v6smallDet_v6tinyRec",
            {
                **base,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_type": ModelType.SMALL,
                "Det.lang_type": LangDet.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_type": ModelType.TINY,
                "Rec.lang_type": LangRec.CH,
            },
        ),
        (
            "v4mobDet_v6smallRec",
            {
                **base,
                "Det.ocr_version": OCRVersion.PPOCRV4,
                "Det.model_type": ModelType.MOBILE,
                "Det.lang_type": LangDet.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_type": ModelType.SMALL,
                "Rec.lang_type": LangRec.CH,
            },
        ),
        (
            "v6_small",
            {
                **base,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_type": ModelType.SMALL,
                "Det.lang_type": LangDet.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_type": ModelType.SMALL,
                "Rec.lang_type": LangRec.CH,
            },
        ),
    ]


# 各模型在 rapidocr/models 下的实际文件映射，用于可靠记录精确磁盘体积（MB）
MODEL_FILES: dict[str, tuple[str, str]] = {
    "v4_mobile": ("ch_PP-OCRv4_det_mobile.onnx", "ch_PP-OCRv4_rec_mobile.onnx"),
    "v5_mobile": ("ch_PP-OCRv5_det_mobile.onnx", "ch_PP-OCRv5_rec_mobile.onnx"),
    "v6_tiny": ("PP-OCRv6_det_tiny.onnx", "PP-OCRv6_rec_tiny.onnx"),
    "v4mobDet_v6tinyRec": ("ch_PP-OCRv4_det_mobile.onnx", "PP-OCRv6_rec_tiny.onnx"),
    "v6smallDet_v6tinyRec": ("PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_tiny.onnx"),
    "v4mobDet_v6smallRec": ("ch_PP-OCRv4_det_mobile.onnx", "PP-OCRv6_rec_small.onnx"),
    "v6_small": ("PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx"),
}


def inspect_engine_meta(cfg_name: str, engine: RapidOCR) -> dict:
    import rapidocr as rapidocr_pkg

    models_dir = Path(rapidocr_pkg.__file__).resolve().parent / "models"
    meta: dict = {}
    det_fn, rec_fn = MODEL_FILES[cfg_name]
    for key, fn in [("det", det_fn), ("rec", rec_fn)]:
        p = models_dir / fn
        if p.exists():
            meta[f"{key}_file"] = fn
            meta[f"{key}_bytes"] = p.stat().st_size
            meta[f"{key}_mb"] = round(p.stat().st_size / (1024 * 1024), 2)
    if "det_bytes" in meta and "rec_bytes" in meta:
        meta["total_mb"] = round((meta["det_bytes"] + meta["rec_bytes"]) / (1024 * 1024), 2)
    mod = getattr(engine, "text_rec", None)
    post = getattr(mod, "postprocess_op", None) if mod is not None else None
    chars = getattr(post, "character", None) if post is not None else None
    if chars is not None:
        meta["rec_dict_len"] = len(chars)
    return meta


def extract_tight_rec_crops(imgs_1x: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray, np.ndarray, str]]:
    """无模型偏置的固定像素紧致裁剪框（避开 `+` 图标与装饰框边），供所有识别头公平对比 rec-only。"""
    # 先验证每张目标图尺寸固定，裁剪坐标按人工/像素实测锚定（不依赖 v6_small 自选框）
    # (name, rel_path, (x1, y1, x2, y2) px, expected_exact)
    # 针对顶栏 145110/103 刻意将右边界收缩以避开右侧圆形 (+) 按钮
    fixed_specs: list[tuple[str, str, tuple[int, int, int, int], str]] = [
        ("sanity_109", "frames/21x9/000375.png", (1439, 168, 1583, 257), "109"),
        ("sanity_25_shixiang", "frames/4x3/000373.png", (968, 344, 1083, 444), "25"),
        ("lmd_10187781", "frames/21x9/000375.png", (1348, 70, 1547, 137), "10187781"),
        # 顶栏合成玉/源石右边界收缩，刻意避开右侧圆形 (+) 按钮图标
        ("orundum_145110", "frames/21x9/000375.png", (1637, 42, 1805, 110), "145110"),
        ("orig_103", "frames/21x9/000375.png", (1959, 14, 2075, 82), "103"),
        ("stage_UR-6", "frames/21x9/000305.png", (1844, 112, 1963, 157), "UR-6"),
        ("stage_AP-5", "frames/4x3/000206.png", (1151, 99, 1266, 141), "AP-5"),
        ("timer_085851", "frames/4x3/000139.png", (88, 522, 254, 564), "08:58:51"),
        ("timer_1653035", "frames/4x3/000153.png", (171, 1114, 316, 1148), "165:30:35"),
        ("depot_2777", "frames/16x9/000141.png", (404, 894, 490, 936), "2777"),
        ("stock_833", "frames/4x3/000225.png", (1284, 405, 1381, 436), "已有833"),
        ("danger_delete", "frames/4x3/000376.png", (409, 650, 604, 688), "注销游戏账号"),
    ]
    crops: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    for cname, rel, (x1, y1, x2, y2), exp in fixed_specs:
        im = imgs_1x[rel]
        c1x = im[y1:y2, x1:x2]
        c05x = cv2.resize(
            c1x, (max(4, c1x.shape[1] // 2), max(4, c1x.shape[0] // 2)), interpolation=cv2.INTER_AREA
        )
        crops.append((cname, c1x, c05x, exp))
    return crops


def eval_scale(engine: RapidOCR, imgs: dict[str, np.ndarray], scale_label: str) -> dict:
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    hits = total = 0
    times_ms: list[float] = []
    det_ms_list: list[float] = []
    rec_ms_list: list[float] = []
    misses: list[dict] = []
    hallucinations: list[dict] = []
    total_boxes = 0

    for fname, rel, specs in FRAME_CASES:
        im = imgs[rel]
        t0 = time.perf_counter()
        res = engine(im)
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)
        if getattr(res, "elapse_list", None):
            det_ms_list.append((res.elapse_list[0] or 0.0) * 1000.0)
            rec_ms_list.append((res.elapse_list[2] or 0.0) * 1000.0)

        boxes = list(res.txts) if (res is not None and res.txts) else []
        total_boxes += len(boxes)

        expected_nums = [exp for ft, exp in specs if ft == "num_exact"]
        for exp, got in detect_numeric_hallucinations(expected_nums, boxes):
            hallucinations.append({"frame": fname, "expect": exp, "hallucinated": got})

        for ft, exp in specs:
            total += 1
            by_type[ft][1] += 1
            ok, _ = box_matches(ft, exp, boxes)
            if ok:
                hits += 1
                by_type[ft][0] += 1
            else:
                # 找最相近的框帮助排障
                near = [b for b in boxes if exp[:2].upper() in b.upper() or (len(exp) >= 3 and exp[-2:].upper() in b.upper())][:4]
                misses.append({"frame": fname, "type": ft, "expect": exp, "near": near})

    stimes = sorted(times_ms)
    p95_idx = min(len(stimes) - 1, int(round(0.95 * (len(stimes) - 1))))
    return {
        "scale": scale_label,
        "hits": hits,
        "total": total,
        "acc": round(hits / total * 100, 2),
        "by_type": {
            k: {"hits": v[0], "total": v[1], "acc": round(v[0] / v[1] * 100, 1)}
            for k, v in sorted(by_type.items())
        },
        "mean_ms": round(statistics.mean(times_ms), 1),
        "p50_ms": round(statistics.median(times_ms), 1),
        "p95_ms": round(stimes[p95_idx], 1),
        "det_mean_ms": round(statistics.mean(det_ms_list), 1) if det_ms_list else 0.0,
        "rec_mean_ms": round(statistics.mean(rec_ms_list), 1) if rec_ms_list else 0.0,
        "avg_boxes_per_frame": round(total_boxes / len(FRAME_CASES), 1),
        "num_10x_hallucinations": hallucinations,
        "misses": misses,
    }


def eval_rec_only(engine: RapidOCR, crops: list[tuple[str, np.ndarray, np.ndarray, str]], half: bool) -> dict:
    hits = 0
    times: list[float] = []
    misses: list[dict] = []
    for cname, c1x, c05x, exp in crops:
        img = c05x if half else c1x
        t0 = time.perf_counter()
        res = engine(img, use_det=False, use_cls=False)
        times.append((time.perf_counter() - t0) * 1000.0)
        got = norm_box("".join(res.txts)) if (res is not None and res.txts) else ""
        exp_n = norm_box(exp)
        ok = (got == exp_n) or (strip_plus_suffix(got) == exp_n) or (exp in ("UR-6", "AP-5") and got.upper().endswith(exp))
        if ok:
            hits += 1
        else:
            misses.append({"crop": cname, "expect": exp, "got": got})
    return {
        "hits": hits,
        "total": len(crops),
        "acc": round(hits / len(crops) * 100, 1),
        "mean_ms": round(statistics.mean(times), 2),
        "p50_ms": round(statistics.median(times), 2),
        "misses": misses,
    }


def main() -> None:
    imgs_1x: dict[str, np.ndarray] = {}
    imgs_05x: dict[str, np.ndarray] = {}
    for _, rel, _ in FRAME_CASES:
        if rel not in imgs_1x:
            im = cv2.imread(str(ROOT / rel))
            assert im is not None, f"Missing {ROOT / rel}"
            imgs_1x[rel] = im
            imgs_05x[rel] = cv2.resize(
                im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA
            )

    tight_crops = extract_tight_rec_crops(imgs_1x)
    print(f"Prepared {len(FRAME_CASES)} frames (1.0x + 0.5x) and {len(tight_crops)} tight rec-only crops.\n")

    results: dict[str, dict] = {}
    for cfg_name, params in build_configs():
        eng = RapidOCR(params=params)
        _ = eng(imgs_1x[FRAME_CASES[0][1]])  # warmup + trigger lazy load
        meta = inspect_engine_meta(cfg_name, eng)

        r1x = eval_scale(eng, imgs_1x, "1.0x")
        r05x = eval_scale(eng, imgs_05x, "0.5x")
        rec1x = eval_rec_only(eng, tight_crops, half=False)
        rec05x = eval_rec_only(eng, tight_crops, half=True)

        results[cfg_name] = {
            "meta": meta,
            "full_1x": r1x,
            "half_05x": r05x,
            "rec_only_1x": rec1x,
            "rec_only_05x": rec05x,
        }

        print(
            f"[{cfg_name:21s}] {meta.get('total_mb','?'):>5}MB (dict={meta.get('rec_dict_len','?')}) | "
            f"1.0x: {r1x['hits']:3d}/{r1x['total']} ({r1x['acc']:6.2f}%) num={r1x['by_type']['num_exact']['hits']}/{r1x['by_type']['num_exact']['total']} "
            f"danger={r1x['by_type']['danger_strict']['hits']}/{r1x['by_type']['danger_strict']['total']} 10xHall={len(r1x['num_10x_hallucinations'])} "
            f"mean={r1x['mean_ms']}ms(d={r1x['det_mean_ms']}/r={r1x['rec_mean_ms']}) | "
            f"0.5x: {r05x['hits']:3d}/{r05x['total']} ({r05x['acc']:6.2f}%) num={r05x['by_type']['num_exact']['hits']}/{r05x['by_type']['num_exact']['total']} "
            f"danger={r05x['by_type']['danger_strict']['hits']}/{r05x['by_type']['danger_strict']['total']} 10xHall={len(r05x['num_10x_hallucinations'])} "
            f"mean={r05x['mean_ms']}ms | "
            f"recOnly 1x={rec1x['hits']}/{rec1x['total']}({rec1x['mean_ms']}ms) 0.5x={rec05x['hits']}/{rec05x['total']}({rec05x['mean_ms']}ms)"
        )
        if r1x["num_10x_hallucinations"] or r05x["num_10x_hallucinations"]:
            print("   !! 10x HALLUCINATIONS:", "1x=", r1x["num_10x_hallucinations"], "0.5x=", r05x["num_10x_hallucinations"])
        if r1x["misses"]:
            print("   1.0x misses:", [(m["frame"], m["expect"], m["near"]) for m in r1x["misses"][:10]])
        if r05x["misses"]:
            print("   0.5x misses:", [(m["frame"], m["expect"], m["near"]) for m in r05x["misses"][:10]])
        if rec1x["misses"] or rec05x["misses"]:
            print("   recOnly misses: 1x=", rec1x["misses"], "0.5x=", rec05x["misses"])

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved strict benchmark JSON to {OUT_JSON}")


if __name__ == "__main__":
    main()

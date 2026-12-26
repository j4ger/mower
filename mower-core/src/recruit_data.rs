// 明日方舟国服真实公开招募入池数据
// 数据源：ArknightsGameData zh_CN/gamedata/excel/gacha_table.json (recruitDetail)
//         × training/gamedata/character_table.json（163 名真实公招入池干员，27 个基础标签）。
// 说明：已严格过滤仅保留国服公招池干员（1★ 8 / 2★ 5 / 3★ 16 / 4★ 42 / 5★ 56 / 6★ 36），
//       剔除非公招限定/联动/活动/主线干员（如 W、丰川祥子、玛恩纳、维什戴尔、艾雅法拉、阿米娅、卡缇等）。
// 资源包交付物应转为 mower-packs 中的数据文件；当前先编译期烘焙（plan §6.3）。

/// 招募标签位表（bit → 标签名）。
/// bit 0..=7 职业，bit 8..=9 位置，bit 10..=26 属性词（不含选择器「资深干员」/「高级资深干员」）。
pub static RECRUIT_TAGS: &[&str] = &[
    "先锋",
    "近卫",
    "狙击",
    "术师",
    "特种",
    "医疗",
    "辅助",
    "重装",
    "近战位",
    "远程位",
    "位移",
    "元素",
    "减速",
    "削弱",
    "召唤",
    "快速复活",
    "控场",
    "支援",
    "支援机械",
    "新手",
    "治疗",
    "爆发",
    "生存",
    "群攻",
    "费用回复",
    "输出",
    "防护",
];

/// 单个干员的招募数据：名字、稀有度（1-6）、标签位掩码。
pub struct RawOp {
    pub name: &'static str,
    pub tier: u8,
    pub mask: u32,
}

/// 国服公开招募真实入池干员表（对照 gacha_table.json recruitDetail 严格过滤）。
pub static RECRUIT_OPS: &[RawOp] = &[
    RawOp {
        name: "12F",
        tier: 2,
        mask: 0x00080208,
    },
    RawOp {
        name: "CONFESS-47",
        tier: 1,
        mask: 0x00050101,
    },
    RawOp {
        name: "Castle-3",
        tier: 1,
        mask: 0x00060102,
    },
    RawOp {
        name: "Friston-3",
        tier: 1,
        mask: 0x04040180,
    },
    RawOp {
        name: "GALLUS²",
        tier: 1,
        mask: 0x00042208,
    },
    RawOp {
        name: "Lancet-2",
        tier: 1,
        mask: 0x00140220,
    },
    RawOp {
        name: "PhonoR-0",
        tier: 1,
        mask: 0x00040A40,
    },
    RawOp {
        name: "THRM-EX",
        tier: 1,
        mask: 0x00240110,
    },
    RawOp {
        name: "临光",
        tier: 5,
        mask: 0x04100180,
    },
    RawOp {
        name: "乌有",
        tier: 5,
        mask: 0x02008110,
    },
    RawOp {
        name: "伊芙利特",
        tier: 6,
        mask: 0x00802208,
    },
    RawOp {
        name: "傀影",
        tier: 6,
        mask: 0x02018110,
    },
    RawOp {
        name: "克洛丝",
        tier: 3,
        mask: 0x02000204,
    },
    RawOp {
        name: "凛冬",
        tier: 5,
        mask: 0x01020101,
    },
    RawOp {
        name: "凯尔希",
        tier: 6,
        mask: 0x00104220,
    },
    RawOp {
        name: "初雪",
        tier: 5,
        mask: 0x00002240,
    },
    RawOp {
        name: "刻俄柏",
        tier: 6,
        mask: 0x02010208,
    },
    RawOp {
        name: "刻刀",
        tier: 4,
        mask: 0x02200102,
    },
    RawOp {
        name: "华法琳",
        tier: 5,
        mask: 0x00120220,
    },
    RawOp {
        name: "卡夫卡",
        tier: 5,
        mask: 0x00018110,
    },
    RawOp {
        name: "卡涅利安",
        tier: 6,
        mask: 0x04800208,
    },
    RawOp {
        name: "卡达",
        tier: 4,
        mask: 0x02010208,
    },
    RawOp {
        name: "古米",
        tier: 4,
        mask: 0x04100180,
    },
    RawOp {
        name: "可颂",
        tier: 5,
        mask: 0x04000580,
    },
    RawOp {
        name: "史尔特尔",
        tier: 6,
        mask: 0x02000102,
    },
    RawOp {
        name: "史都华德",
        tier: 3,
        mask: 0x02000208,
    },
    RawOp {
        name: "吽",
        tier: 5,
        mask: 0x04100180,
    },
    RawOp {
        name: "四月",
        tier: 5,
        mask: 0x02000204,
    },
    RawOp {
        name: "因陀罗",
        tier: 5,
        mask: 0x02400102,
    },
    RawOp {
        name: "地灵",
        tier: 4,
        mask: 0x00001240,
    },
    RawOp {
        name: "塞雷娅",
        tier: 6,
        mask: 0x04120180,
    },
    RawOp {
        name: "夜刀",
        tier: 2,
        mask: 0x00080101,
    },
    RawOp {
        name: "夜烟",
        tier: 4,
        mask: 0x02002208,
    },
    RawOp {
        name: "夜莺",
        tier: 6,
        mask: 0x00120220,
    },
    RawOp {
        name: "夜魔",
        tier: 5,
        mask: 0x02101208,
    },
    RawOp {
        name: "奥斯塔",
        tier: 5,
        mask: 0x00800204,
    },
    RawOp {
        name: "孑",
        tier: 4,
        mask: 0x02008110,
    },
    RawOp {
        name: "守林人",
        tier: 5,
        mask: 0x02200204,
    },
    RawOp {
        name: "安哲拉",
        tier: 5,
        mask: 0x02001204,
    },
    RawOp {
        name: "安德切尔",
        tier: 3,
        mask: 0x02000204,
    },
    RawOp {
        name: "安比尔",
        tier: 4,
        mask: 0x02001204,
    },
    RawOp {
        name: "安赛尔",
        tier: 3,
        mask: 0x00100220,
    },
    RawOp {
        name: "宴",
        tier: 4,
        mask: 0x02400102,
    },
    RawOp {
        name: "山",
        tier: 6,
        mask: 0x02400102,
    },
    RawOp {
        name: "崖心",
        tier: 5,
        mask: 0x02000510,
    },
    RawOp {
        name: "嵯峨",
        tier: 6,
        mask: 0x03000101,
    },
    RawOp {
        name: "巡林者",
        tier: 2,
        mask: 0x00080204,
    },
    RawOp {
        name: "巫恋",
        tier: 5,
        mask: 0x00002240,
    },
    RawOp {
        name: "布洛卡",
        tier: 5,
        mask: 0x00C00102,
    },
    RawOp {
        name: "帕拉斯",
        tier: 6,
        mask: 0x02020102,
    },
    RawOp {
        name: "幽灵鲨",
        tier: 5,
        mask: 0x00C00102,
    },
    RawOp {
        name: "异客",
        tier: 6,
        mask: 0x02000208,
    },
    RawOp {
        name: "德克萨斯",
        tier: 5,
        mask: 0x01010101,
    },
    RawOp {
        name: "惊蛰",
        tier: 5,
        mask: 0x02000208,
    },
    RawOp {
        name: "慑砂",
        tier: 5,
        mask: 0x00802204,
    },
    RawOp {
        name: "慕斯",
        tier: 4,
        mask: 0x02000102,
    },
    RawOp {
        name: "推进之王",
        tier: 6,
        mask: 0x03000101,
    },
    RawOp {
        name: "斑点",
        tier: 3,
        mask: 0x04100180,
    },
    RawOp {
        name: "断崖",
        tier: 5,
        mask: 0x02800102,
    },
    RawOp {
        name: "斯卡蒂",
        tier: 6,
        mask: 0x02400102,
    },
    RawOp {
        name: "早露",
        tier: 6,
        mask: 0x02010204,
    },
    RawOp {
        name: "星极",
        tier: 5,
        mask: 0x06000102,
    },
    RawOp {
        name: "星熊",
        tier: 6,
        mask: 0x06000180,
    },
    RawOp {
        name: "普罗旺斯",
        tier: 5,
        mask: 0x02000204,
    },
    RawOp {
        name: "暗索",
        tier: 4,
        mask: 0x00000510,
    },
    RawOp {
        name: "月禾",
        tier: 5,
        mask: 0x00420240,
    },
    RawOp {
        name: "月见夜",
        tier: 3,
        mask: 0x02000102,
    },
    RawOp {
        name: "末药",
        tier: 4,
        mask: 0x00100220,
    },
    RawOp {
        name: "杜宾",
        tier: 4,
        mask: 0x02020102,
    },
    RawOp {
        name: "杜林",
        tier: 2,
        mask: 0x00080208,
    },
    RawOp {
        name: "杰克",
        tier: 4,
        mask: 0x02000102,
    },
    RawOp {
        name: "杰西卡",
        tier: 4,
        mask: 0x02400204,
    },
    RawOp {
        name: "松果",
        tier: 4,
        mask: 0x02800204,
    },
    RawOp {
        name: "极境",
        tier: 5,
        mask: 0x01020101,
    },
    RawOp {
        name: "格劳克斯",
        tier: 5,
        mask: 0x00011240,
    },
    RawOp {
        name: "格雷伊",
        tier: 4,
        mask: 0x00801208,
    },
    RawOp {
        name: "桃金娘",
        tier: 4,
        mask: 0x01100101,
    },
    RawOp {
        name: "桑葚",
        tier: 5,
        mask: 0x00100220,
    },
    RawOp {
        name: "梅",
        tier: 4,
        mask: 0x02001204,
    },
    RawOp {
        name: "梅尔",
        tier: 5,
        mask: 0x00014240,
    },
    RawOp {
        name: "梓兰",
        tier: 3,
        mask: 0x00001240,
    },
    RawOp {
        name: "棘刺",
        tier: 6,
        mask: 0x06000102,
    },
    RawOp {
        name: "森蚺",
        tier: 6,
        mask: 0x06400180,
    },
    RawOp {
        name: "槐琥",
        tier: 5,
        mask: 0x0000A110,
    },
    RawOp {
        name: "正义骑士号",
        tier: 1,
        mask: 0x00060204,
    },
    RawOp {
        name: "水月",
        tier: 6,
        mask: 0x02010110,
    },
    RawOp {
        name: "泡普卡",
        tier: 3,
        mask: 0x00C00102,
    },
    RawOp {
        name: "泡泡",
        tier: 4,
        mask: 0x04000180,
    },
    RawOp {
        name: "波登可",
        tier: 4,
        mask: 0x00101240,
    },
    RawOp {
        name: "泥岩",
        tier: 6,
        mask: 0x06400180,
    },
    RawOp {
        name: "流星",
        tier: 4,
        mask: 0x02002204,
    },
    RawOp {
        name: "深靛",
        tier: 4,
        mask: 0x02010208,
    },
    RawOp {
        name: "清流",
        tier: 4,
        mask: 0x00120220,
    },
    RawOp {
        name: "清道夫",
        tier: 4,
        mask: 0x03000101,
    },
    RawOp {
        name: "温蒂",
        tier: 6,
        mask: 0x02010510,
    },
    RawOp {
        name: "火神",
        tier: 5,
        mask: 0x06400180,
    },
    RawOp {
        name: "灰喉",
        tier: 5,
        mask: 0x02000204,
    },
    RawOp {
        name: "炎熔",
        tier: 3,
        mask: 0x00800208,
    },
    RawOp {
        name: "煌",
        tier: 6,
        mask: 0x02400102,
    },
    RawOp {
        name: "熔泉",
        tier: 5,
        mask: 0x02000204,
    },
    RawOp {
        name: "燧石",
        tier: 5,
        mask: 0x02000102,
    },
    RawOp {
        name: "爱丽丝",
        tier: 5,
        mask: 0x02000208,
    },
    RawOp {
        name: "狮蝎",
        tier: 5,
        mask: 0x02400110,
    },
    RawOp {
        name: "猎蜂",
        tier: 4,
        mask: 0x02000102,
    },
    RawOp {
        name: "玫兰莎",
        tier: 3,
        mask: 0x02400102,
    },
    RawOp {
        name: "琴柳",
        tier: 6,
        mask: 0x01020101,
    },
    RawOp {
        name: "瑕光",
        tier: 6,
        mask: 0x06100180,
    },
    RawOp {
        name: "白金",
        tier: 5,
        mask: 0x02000204,
    },
    RawOp {
        name: "白雪",
        tier: 4,
        mask: 0x00801204,
    },
    RawOp {
        name: "白面鸮",
        tier: 5,
        mask: 0x00120220,
    },
    RawOp {
        name: "真理",
        tier: 5,
        mask: 0x02001240,
    },
    RawOp {
        name: "石棉",
        tier: 5,
        mask: 0x06000180,
    },
    RawOp {
        name: "砾",
        tier: 4,
        mask: 0x04008110,
    },
    RawOp {
        name: "空弦",
        tier: 6,
        mask: 0x02000204,
    },
    RawOp {
        name: "空爆",
        tier: 3,
        mask: 0x00800204,
    },
    RawOp {
        name: "米格鲁",
        tier: 3,
        mask: 0x04000180,
    },
    RawOp {
        name: "絮雨",
        tier: 5,
        mask: 0x00100220,
    },
    RawOp {
        name: "红",
        tier: 5,
        mask: 0x00018110,
    },
    RawOp {
        name: "红云",
        tier: 4,
        mask: 0x02000204,
    },
    RawOp {
        name: "红豆",
        tier: 4,
        mask: 0x03000101,
    },
    RawOp {
        name: "绮良",
        tier: 5,
        mask: 0x02400110,
    },
    RawOp {
        name: "缠丸",
        tier: 4,
        mask: 0x02400102,
    },
    RawOp {
        name: "罗比菈塔",
        tier: 4,
        mask: 0x04020140,
    },
    RawOp {
        name: "羽毛笔",
        tier: 5,
        mask: 0x02000102,
    },
    RawOp {
        name: "翎羽",
        tier: 3,
        mask: 0x03000101,
    },
    RawOp {
        name: "能天使",
        tier: 6,
        mask: 0x02000204,
    },
    RawOp {
        name: "艾丝黛尔",
        tier: 4,
        mask: 0x00C00102,
    },
    RawOp {
        name: "芙蓉",
        tier: 3,
        mask: 0x00100220,
    },
    RawOp {
        name: "芬",
        tier: 3,
        mask: 0x01000101,
    },
    RawOp {
        name: "芳汀",
        tier: 4,
        mask: 0x02000102,
    },
    RawOp {
        name: "苇草",
        tier: 5,
        mask: 0x03000101,
    },
    RawOp {
        name: "苏苏洛",
        tier: 4,
        mask: 0x00100220,
    },
    RawOp {
        name: "莫斯提马",
        tier: 6,
        mask: 0x00830208,
    },
    RawOp {
        name: "莱恩哈特",
        tier: 5,
        mask: 0x00A00208,
    },
    RawOp {
        name: "蓝毒",
        tier: 5,
        mask: 0x02000204,
    },
    RawOp {
        name: "蛇屠箱",
        tier: 4,
        mask: 0x04000180,
    },
    RawOp {
        name: "蜜蜡",
        tier: 5,
        mask: 0x04800208,
    },
    RawOp {
        name: "角峰",
        tier: 4,
        mask: 0x04000180,
    },
    RawOp {
        name: "诗怀雅",
        tier: 5,
        mask: 0x02020102,
    },
    RawOp {
        name: "调香师",
        tier: 4,
        mask: 0x00100220,
    },
    RawOp {
        name: "豆苗",
        tier: 4,
        mask: 0x01004201,
    },
    RawOp {
        name: "贾维",
        tier: 5,
        mask: 0x03000101,
    },
    RawOp {
        name: "赤冬",
        tier: 5,
        mask: 0x02400102,
    },
    RawOp {
        name: "赫拉格",
        tier: 6,
        mask: 0x02400102,
    },
    RawOp {
        name: "赫默",
        tier: 5,
        mask: 0x00100220,
    },
    RawOp {
        name: "远山",
        tier: 4,
        mask: 0x00800208,
    },
    RawOp {
        name: "送葬人",
        tier: 5,
        mask: 0x00800204,
    },
    RawOp {
        name: "酸糖",
        tier: 4,
        mask: 0x02000204,
    },
    RawOp {
        name: "铃兰",
        tier: 6,
        mask: 0x02021240,
    },
    RawOp {
        name: "银灰",
        tier: 6,
        mask: 0x02020102,
    },
    RawOp {
        name: "闪灵",
        tier: 6,
        mask: 0x00120220,
    },
    RawOp {
        name: "阿",
        tier: 6,
        mask: 0x02020210,
    },
    RawOp {
        name: "阿消",
        tier: 4,
        mask: 0x00000510,
    },
    RawOp {
        name: "陈",
        tier: 6,
        mask: 0x02200102,
    },
    RawOp {
        name: "陨星",
        tier: 5,
        mask: 0x00802204,
    },
    RawOp {
        name: "雷蛇",
        tier: 5,
        mask: 0x06000180,
    },
    RawOp {
        name: "霜叶",
        tier: 4,
        mask: 0x02001102,
    },
    RawOp {
        name: "风笛",
        tier: 6,
        mask: 0x03000101,
    },
    RawOp {
        name: "食铁兽",
        tier: 5,
        mask: 0x00001510,
    },
    RawOp {
        name: "香草",
        tier: 3,
        mask: 0x01000101,
    },
    RawOp {
        name: "麦哲伦",
        tier: 6,
        mask: 0x02021240,
    },
    RawOp {
        name: "黑",
        tier: 6,
        mask: 0x02000204,
    },
    RawOp {
        name: "黑角",
        tier: 2,
        mask: 0x00080180,
    },
];

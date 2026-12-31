//! 跨宽高比作战棋盘、待部署槽位与干员轮盘几何投影。
//!
//! 为什么统一基于 Unity `CanvasScaler(Expand, 16:9)` 标定（而非硬编码像素比例）：
//! - 真机屏幕横跨 16:9、20:9、21.8:9（HyperOS 2656×1220）与 4:3 平板；
//! - 战场 3D 透视棋盘居中落在 16:9 参考视口内，呈上窄下宽的等腰梯形；
//! - 底部待部署卡槽贴右下角锚定并按短边参考尺度 `s = unity_scale(fw, fh)` 缩放，
//!   轮盘撤退/技能按钮与划向拖拽长度同样跟随 `s`，因此一套标定可跨全宽高比稳定命中中心。

use serde::{Deserialize, Serialize};

use crate::combat::types::{CombatDirection, CombatError, NormRect};

/// 边缘安全触控留白：防止最外圈格子划向或轮盘点击贴到系统返回手势区。
const SAFE_TOUCH_MIN: f32 = 0.015;
const SAFE_TOUCH_MAX: f32 = 0.985;

/// 战场透视梯形网格规格（四个角点使用居中 16:9 参考视口归一化坐标 `[0.0, 1.0]`）。
#[derive(uniffi::Record, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    pub rows: u8,
    pub cols: u8,
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub top_right_x: f32,
    pub top_right_y: f32,
    pub bottom_left_x: f32,
    pub bottom_left_y: f32,
    pub bottom_right_x: f32,
    pub bottom_right_y: f32,
}

impl Default for GridSpec {
    fn default() -> Self {
        Self::default_10x14()
    }
}

impl GridSpec {
    /// 默认 10×14 战场透视梯形（留出顶部 HUD 与底部待部署栏空间）。
    pub fn default_10x14() -> Self {
        Self::with_dimensions(10, 14)
    }

    /// 按自定义行列数（如 10×16、12×16）构建标准透视梯形棋盘。
    pub fn with_dimensions(rows: u8, cols: u8) -> Self {
        Self {
            rows,
            cols,
            top_left_x: 0.15,
            top_left_y: 0.13,
            top_right_x: 0.85,
            top_right_y: 0.13,
            bottom_left_x: 0.08,
            bottom_left_y: 0.80,
            bottom_right_x: 0.92,
            bottom_right_y: 0.80,
        }
    }

    /// 校验网格维度与梯形角点是否有限、单调且位于 `[0.0, 1.0]` 内。
    pub fn validate(&self) -> Result<(), CombatError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(CombatError::InvalidConfig(format!(
                "GridSpec 行列数必须 >= 1，实际: {}x{}",
                self.rows, self.cols
            )));
        }
        let coords = [
            self.top_left_x,
            self.top_left_y,
            self.top_right_x,
            self.top_right_y,
            self.bottom_left_x,
            self.bottom_left_y,
            self.bottom_right_x,
            self.bottom_right_y,
        ];
        if coords
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0)
        {
            return Err(CombatError::InvalidConfig(
                "GridSpec 角点坐标必须为 [0.0, 1.0] 内的有限值".into(),
            ));
        }
        if self.top_left_x >= self.top_right_x || self.bottom_left_x >= self.bottom_right_x {
            return Err(CombatError::InvalidConfig(
                "GridSpec 左右角点反转（left_x 必须小于 right_x）".into(),
            ));
        }
        if self.top_left_y >= self.bottom_left_y || self.top_right_y >= self.bottom_right_y {
            return Err(CombatError::InvalidConfig(
                "GridSpec 上下角点反转（top_y 必须小于 bottom_y）".into(),
            ));
        }
        Ok(())
    }

    /// 双线性透视插值：将棋盘归一化参数 `(u, v) ∈ [0, 1]²` 映射至 16:9 视口坐标。
    #[inline]
    fn sample_viewport(&self, u: f32, v: f32) -> (f32, f32) {
        let tx = self.top_left_x + u * (self.top_right_x - self.top_left_x);
        let ty = self.top_left_y + u * (self.top_right_y - self.top_left_y);
        let bx = self.bottom_left_x + u * (self.bottom_right_x - self.bottom_left_x);
        let by = self.bottom_left_y + u * (self.bottom_right_y - self.bottom_left_y);
        (tx + v * (bx - tx), ty + v * (by - ty))
    }
}

/// 底部右锚定待部署物理卡槽最大扫描数（明日方舟编队上限 12 人，高费居右 `p=0`、低费居左 `p=N-1`）。
pub const MAX_PHYS_DOCK_SLOTS: usize = 12;

/// 底部待部署干员槽位规格（右边缘锚定，全部尺寸以 Unity 短边尺度 `s` 为单位）。
///
/// 为什么从右向左编号 `0..slot_count`：
/// 明日方舟待部署手牌区贴右下角对齐，槽位 `0` 固定在最右侧，扩展 `slot_count` 时既有槽位坐标不变。
#[derive(uniffi::Record, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DockSpec {
    pub slot_count: u8,
    pub right_margin_s: f32,
    pub bottom_center_s: f32,
    pub slot_width_s: f32,
    pub slot_height_s: f32,
    pub slot_gap_s: f32,
}

impl Default for DockSpec {
    fn default() -> Self {
        // 实机（2400×1080 扣黑边 act_h=988 等横屏）标定：明日方舟底部手牌贴右边缘紧密排列，
        // 每卡宽约 0.1635*s、高约 0.172*s，槽位中心距底边约 0.088*s。
        Self {
            slot_count: 8,
            right_margin_s: 0.002,
            bottom_center_s: 0.088,
            slot_width_s: 0.162,
            slot_height_s: 0.172,
            slot_gap_s: 0.002,
        }
    }
}

impl DockSpec {
    pub fn validate(&self) -> Result<(), CombatError> {
        if self.slot_count == 0 {
            return Err(CombatError::InvalidConfig(
                "DockSpec.slot_count 必须 >= 1".into(),
            ));
        }
        let vals = [
            self.right_margin_s,
            self.bottom_center_s,
            self.slot_width_s,
            self.slot_height_s,
            self.slot_gap_s,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InvalidConfig(
                "DockSpec 包含非有限浮点数".into(),
            ));
        }
        if self.right_margin_s < 0.0
            || self.bottom_center_s <= 0.0
            || self.slot_width_s <= 0.0
            || self.slot_height_s <= 0.0
            || self.slot_gap_s < 0.0
        {
            return Err(CombatError::InvalidConfig(
                "DockSpec 边距或槽位尺寸非法".into(),
            ));
        }
        Ok(())
    }
}

/// 干员选中轮盘（撤退/技能按钮偏移）及部署朝向划动距离规格（单位：Unity `s`）。
#[derive(uniffi::Record, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadialSpec {
    pub retreat_dx_s: f32,
    pub retreat_dy_s: f32,
    pub skill_dx_s: f32,
    pub skill_dy_s: f32,
    pub button_radius_s: f32,
    pub dir_drag_s: f32,
}

impl Default for RadialSpec {
    fn default() -> Self {
        // 实机 2400×1080 选人菱形实测标定：技能按钮 (+0.196s, +0.160s) 与撤退按钮 (-0.196s, -0.160s) 严格中心对称
        Self {
            retreat_dx_s: -0.196,
            retreat_dy_s: -0.160,
            skill_dx_s: 0.196,
            skill_dy_s: 0.160,
            button_radius_s: 0.052,
            dir_drag_s: 0.180,
        }
    }
}

impl RadialSpec {
    pub fn validate(&self) -> Result<(), CombatError> {
        let vals = [
            self.retreat_dx_s,
            self.retreat_dy_s,
            self.skill_dx_s,
            self.skill_dy_s,
            self.button_radius_s,
            self.dir_drag_s,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(CombatError::InvalidConfig(
                "RadialSpec 包含非有限浮点数".into(),
            ));
        }
        if self.retreat_dx_s.abs() > 2.0
            || self.retreat_dy_s.abs() > 2.0
            || self.skill_dx_s.abs() > 2.0
            || self.skill_dy_s.abs() > 2.0
            || self.button_radius_s <= 0.0
            || self.button_radius_s > 0.5
            || self.dir_drag_s <= 0.0
            || self.dir_drag_s > 1.0
        {
            return Err(CombatError::InvalidConfig(
                "RadialSpec 偏移或半径超出合理范围".into(),
            ));
        }
        Ok(())
    }
}

/// 当前物理帧的 Unity 16:9 展开布局投影上下文（自动兼容顶部/侧边纯黑信箱黑边）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenLayout {
    pub frame_w: u32,
    pub frame_h: u32,
    /// 帧内实际游戏画面有效区（无黑边时等于 `0, 0, frame_w, frame_h`）。
    pub act_x0: u32,
    pub act_y0: u32,
    pub act_w: u32,
    pub act_h: u32,
    pub scale: f32,
    pub vp_x0: f32,
    pub vp_y0: f32,
    pub vp_w: f32,
    pub vp_h: f32,
}

impl ScreenLayout {
    /// 根据帧宽高 `(fw, fh)` 构建跨宽高比投影上下文（默认整帧均为有效游戏区）。
    pub fn new(fw: u32, fh: u32) -> Result<Self, CombatError> {
        Self::with_active_rect(fw, fh, 0, 0, fw, fh)
    }

    /// 根据帧宽高与检测到的非黑边有效区 `(act_x0, act_y0, act_w, act_h)` 构建投影上下文。
    pub fn with_active_rect(
        fw: u32,
        fh: u32,
        act_x0: u32,
        act_y0: u32,
        act_w: u32,
        act_h: u32,
    ) -> Result<Self, CombatError> {
        if fw == 0 || fh == 0 {
            return Err(CombatError::InvalidFrame(format!(
                "帧尺寸必须大于 0，实际: {fw}x{fh}"
            )));
        }
        let (ax, ay, aw, ah) = if act_w > 0
            && act_h > 0
            && act_x0.saturating_add(act_w) <= fw
            && act_y0.saturating_add(act_h) <= fh
        {
            (act_x0, act_y0, act_w, act_h)
        } else {
            (0, 0, fw, fh)
        };
        let scale = unity_scale(aw, ah);
        let vp_h = scale;
        let vp_w = scale * (16.0 / 9.0);
        let vp_x0 = ax as f32 + (aw as f32 - vp_w) * 0.5;
        let vp_y0 = ay as f32 + (ah as f32 - vp_h) * 0.5;
        Ok(Self {
            frame_w: fw,
            frame_h: fh,
            act_x0: ax,
            act_y0: ay,
            act_w: aw,
            act_h: ah,
            scale,
            vp_x0,
            vp_y0,
            vp_w,
            vp_h,
        })
    }

    /// 将 16:9 参考视口归一化坐标 `(vx, vy)` 投影到整帧归一化坐标 `[0.0, 1.0]`。
    #[inline]
    pub fn viewport_to_norm(&self, vx: f32, vy: f32) -> (f32, f32) {
        let px = self.vp_x0 + vx * self.vp_w;
        let py = self.vp_y0 + vy * self.vp_h;
        (px / self.frame_w as f32, py / self.frame_h as f32)
    }

    /// 将物理像素坐标 `(px, py)` 转换为整帧归一化坐标。
    #[inline]
    pub fn px_to_norm(&self, px: f32, py: f32) -> (f32, f32) {
        (px / self.frame_w as f32, py / self.frame_h as f32)
    }
}

/// Unity `CanvasScaler(Expand, 16:9)` 参考短边尺度 `s`（对横屏、方屏与竖屏均保证 `vp_w <= fw && vp_h <= fh`）。
///
/// - 宽屏（>= 16:9，如 16:9 / 20:9 / 21.8:9 HyperOS）：`s = fh`；
/// - 窄横屏（如 4:3 平板）与竖屏（如 9:20）：`s = fw * 9 / 16`，避免 16:9 视口横向溢出屏幕边界。
#[inline]
pub fn unity_scale(fw: u32, fh: u32) -> f32 {
    if fw == 0 || fh == 0 {
        return 0.0;
    }
    let w = fw as f32;
    let h = fh as f32;
    h.min(w * (9.0 / 16.0))
}

/// 零堆分配探测原始 RGBA 帧四周的纯黑信箱/刘海黑边，返回有效游戏视口 `(x0, y0, w, h)`。
///
/// 为什么必须自动扣除黑边：
/// Waydroid 或带挖孔/比例裁剪的真机常在顶部/两侧附加纯黑状态栏黑边（如 2400×1080 顶部 92px），
/// 若按整帧尺寸做 3D 透视投影会导致全图地块整体偏高半格而无法落地部署；
/// 若画面本身全黑或裁剪后不足原尺寸 60%（如切场黑屏），安全回退整帧 `(0, 0, w, h)`。
pub fn detect_active_viewport(rgba: &[u8], w: u32, h: u32, stride: usize) -> (u32, u32, u32, u32) {
    let sw = w as usize;
    let sh = h as usize;
    if sw < 64 || sh < 64 || stride < sw * 4 {
        return (0, 0, w, h);
    }
    let min_len = (sh - 1).saturating_mul(stride).saturating_add(sw * 4);
    if rgba.len() < min_len {
        return (0, 0, w, h);
    }

    let is_black_row = |y: usize| -> bool {
        let row_off = y * stride;
        let margin = sw / 16;
        let span = sw.saturating_sub(2 * margin).max(1);
        for i in 0..16usize {
            let x = (margin + (i * span) / 16).min(sw - 1);
            let off = row_off + x * 4;
            if rgba[off] > 4 || rgba[off + 1] > 4 || rgba[off + 2] > 4 {
                return false;
            }
        }
        true
    };

    let is_black_col = |x: usize, y_lo: usize, y_hi: usize| -> bool {
        let span = y_hi.saturating_sub(y_lo).max(1);
        for i in 0..12usize {
            let y = (y_lo + (i * span) / 12).min(sh - 1);
            let off = y * stride + x * 4;
            if rgba[off] > 4 || rgba[off + 1] > 4 || rgba[off + 2] > 4 {
                return false;
            }
        }
        true
    };

    let max_crop_y = (sh * 35) / 100;
    let mut top = 0usize;
    while top < max_crop_y && is_black_row(top) {
        top += 1;
    }
    let mut bot = sh;
    let min_bot = sh.saturating_sub(max_crop_y);
    while bot > min_bot && bot > top + 1 && is_black_row(bot - 1) {
        bot -= 1;
    }

    let max_crop_x = (sw * 35) / 100;
    let mut left = 0usize;
    while left < max_crop_x && is_black_col(left, top, bot) {
        left += 1;
    }
    let mut right = sw;
    let min_right = sw.saturating_sub(max_crop_x);
    while right > min_right && right > left + 1 && is_black_col(right - 1, top, bot) {
        right -= 1;
    }

    let aw = right.saturating_sub(left);
    let ah = bot.saturating_sub(top);
    let cropped = left + (sw - right) + top + (sh - bot);
    // 至少存在 4px 黑边且有效画面仍占原图 >=60% 才生效（过滤全黑过渡帧与单像素噪声）
    if cropped >= 4 && aw * 100 >= sw * 60 && ah * 100 >= sh * 60 {
        (left as u32, top as u32, aw as u32, ah as u32)
    } else {
        (0, 0, w, h)
    }
}

/// 严格校验归一化坐标：仅当 `(x, y)` 均为有限浮点数且位于 `[0.0, 1.0]` 时返回 `Some((x, y))`。
///
/// 为什么严禁在此静默 clamp：任何 NaN/Inf/越界坐标必须上浮触发 `FailSafe`，
/// 遵循「宁停不乱点」安全铁律。
#[inline]
pub fn sanitize_norm(x: f32, y: f32) -> Option<(f32, f32)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        return None;
    }
    Some((x, y))
}

/// 可选的逐格精确 3D 透视投影查找表（由 `StagePreset` 的 `CameraProjection` 按物理帧分辨率预计算）。
///
/// 为什么使用预计算查找表而非每帧重算 4×4 矩阵乘法：
/// - 4 FPS 热循环内每帧零堆分配、O(1) 数组索引；
/// - 屏蔽 V7 `bottom_up` 行序与屏幕 `top_down` 行序的差异，使手势规划器与幽灵覆层永不上下颠倒；
/// - 未加载关卡预设时回退至 `GridSpec` 四角梯形插值，保持零模型模式完全向后兼容。
#[derive(Clone, Debug, PartialEq)]
pub struct TileProjectionTable {
    pub frame_w: u32,
    pub frame_h: u32,
    pub rows: u8,
    pub cols: u8,
    /// 按 `row * cols + col` 排列的归一化格点中心 `(nx, ny)`（正常视角 `view`）。
    pub centers: Vec<Option<(f32, f32)>>,
    /// 按 `row * cols + col` 排列的侧视角归一化格点中心 `(nx, ny)`（选中干员弹轮盘时的 `view_side` 10° 偏转相机）。
    pub side_centers: Vec<Option<(f32, f32)>>,
    /// 按 `row * cols + col` 排列的归一化轴对齐包围盒。
    pub boxes: Vec<Option<NormRect>>,
}

impl TileProjectionTable {
    /// 校验缓存表是否与当前物理帧尺寸匹配且内部缓冲区完整。
    #[inline]
    pub fn matches_frame(&self, frame_w: u32, frame_h: u32) -> bool {
        let n = (self.rows as usize) * (self.cols as usize);
        self.frame_w == frame_w
            && self.frame_h == frame_h
            && self.centers.len() == n
            && self.side_centers.len() == n
            && self.boxes.len() == n
    }

    /// 校验缓存表是否与当前物理帧尺寸和网格维度完全匹配。
    #[inline]
    pub fn matches(&self, frame_w: u32, frame_h: u32, rows: u8, cols: u8) -> bool {
        self.matches_frame(frame_w, frame_h) && self.rows == rows && self.cols == cols
    }

    /// O(1) 查询 `(row, col)` 的精确归一化中心点（正常视角）。
    #[inline]
    pub fn tile_center(&self, row: u8, col: u8) -> Option<(f32, f32)> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        let idx = (row as usize) * (self.cols as usize) + (col as usize);
        let (x, y) = (*self.centers.get(idx)?)?;
        sanitize_norm(x, y)
    }

    /// O(1) 查询 `(row, col)` 在选中干员侧视角 (`view_side`) 下的归一化中心点，供技能/撤退轮盘锚定。
    #[inline]
    pub fn tile_side_center(&self, row: u8, col: u8) -> Option<(f32, f32)> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        let idx = (row as usize) * (self.cols as usize) + (col as usize);
        let (x, y) = (*self.side_centers.get(idx)?)?;
        sanitize_norm(x, y)
    }

    /// O(1) 查询 `(row, col)` 的精确归一化轴对齐包围盒。
    #[inline]
    pub fn tile_box(&self, row: u8, col: u8) -> Option<NormRect> {
        if row >= self.rows || col >= self.cols {
            return None;
        }
        let idx = (row as usize) * (self.cols as usize) + (col as usize);
        let rect = (*self.boxes.get(idx)?)?;
        let (x0, y0) = sanitize_norm(rect.x0, rect.y0)?;
        let (x1, y1) = sanitize_norm(rect.x1, rect.y1)?;
        if x0 < x1 && y0 < y1 {
            Some(NormRect { x0, y0, x1, y1 })
        } else {
            None
        }
    }
}

/// 优先从精确 3D 投影表解析 `(row, col)` 中心点；仅当未挂载或帧尺寸不匹配时回退至 `GridSpec` 梯形插值。
///
/// 为什么不以 `grid.rows/cols` 过滤精确投影表：
/// 关卡预设加载后，`TileProjectionTable` 持有该关卡权威的 V7 `bottom_up` 3D 透视坐标；
/// 若外部热更新配置时重新传入默认 10×14 `GridSpec`，绝不能因此静默退化为上下颠倒的梯形兜底。
pub fn resolve_tile_center(
    layout: &ScreenLayout,
    grid: &GridSpec,
    proj: Option<&TileProjectionTable>,
    row: u8,
    col: u8,
) -> Option<(f32, f32)> {
    if let Some(table) = proj {
        if table.matches_frame(layout.frame_w, layout.frame_h) {
            return table.tile_center(row, col);
        }
    }
    tile_center(layout, grid, row, col)
}

/// 优先从精确 3D 投影表解析拖拽部署时的侧视角 (`view_side`) `(row, col)` 中心点（无左侧面板 `0.56` 平移下限）。
///
/// 为什么与 [resolve_tile_side_center] 区分：
/// - 从底栏拖出干员卡时游戏直接切到固定 10° 侧视角 `view_side`，全图地块右移约 1 格但不做单格相机居中；
/// - 点选已部署干员开技能/撤退时游戏还会额外平移相机把目标格推至 `>= 0.56 * act_w`（由 `resolve_tile_side_center` 处理）。
pub fn resolve_tile_deploy_center(
    layout: &ScreenLayout,
    grid: &GridSpec,
    proj: Option<&TileProjectionTable>,
    row: u8,
    col: u8,
) -> Option<(f32, f32)> {
    if let Some(table) = proj {
        if table.matches_frame(layout.frame_w, layout.frame_h) {
            return table
                .tile_side_center(row, col)
                .or_else(|| table.tile_center(row, col));
        }
    }
    tile_center(layout, grid, row, col)
}

/// 优先从精确 3D 投影表解析选中干员侧视角 (`view_side`) 下的 `(row, col)` 中心点，供技能/撤退轮盘锚定。
///
/// 为什么对左侧干员施加 `x >= act_x0 + 0.56 * act_w` 相机平移下限：
/// 明日方舟点选已部署干员时左侧会滑出半屏干员信息卡（占左 0..42%），游戏相机会自动右移使被选干员的
/// 技能/撤退菱形中心保持在画面 `>= 56%` 处不被遮挡（实机 `0-1 (3,1)` 实测 `1347.9 / 2400 = 0.5616`）。
pub fn resolve_tile_side_center(
    layout: &ScreenLayout,
    grid: &GridSpec,
    proj: Option<&TileProjectionTable>,
    row: u8,
    col: u8,
) -> Option<(f32, f32)> {
    let base = if let Some(table) = proj {
        if table.matches_frame(layout.frame_w, layout.frame_h) {
            table
                .tile_side_center(row, col)
                .or_else(|| table.tile_center(row, col))
        } else {
            tile_center(layout, grid, row, col)
        }
    } else {
        tile_center(layout, grid, row, col)
    }?;
    let fw = layout.frame_w.max(1) as f32;
    let min_x = ((layout.act_x0 as f32) + 0.56 * (layout.act_w as f32)) / fw;
    sanitize_norm(base.0.max(min_x).min(SAFE_TOUCH_MAX), base.1)
}

/// 优先从精确 3D 投影表解析 `(row, col)` 包围盒；仅当未挂载或帧尺寸不匹配时回退至 `GridSpec` 梯形插值。
pub fn resolve_tile_box(
    layout: &ScreenLayout,
    grid: &GridSpec,
    proj: Option<&TileProjectionTable>,
    row: u8,
    col: u8,
) -> Option<NormRect> {
    if let Some(table) = proj {
        if table.matches_frame(layout.frame_w, layout.frame_h) {
            return table.tile_box(row, col);
        }
    }
    tile_box(layout, grid, row, col)
}

/// 计算战场网格 `(row, col)` 的归一化中心点。
pub fn tile_center(
    layout: &ScreenLayout,
    grid: &GridSpec,
    row: u8,
    col: u8,
) -> Option<(f32, f32)> {
    grid.validate().ok()?;
    if row >= grid.rows || col >= grid.cols {
        return None;
    }
    let u = (col as f32 + 0.5) / grid.cols as f32;
    let v = (row as f32 + 0.5) / grid.rows as f32;
    let (vx, vy) = grid.sample_viewport(u, v);
    let (nx, ny) = layout.viewport_to_norm(vx, vy);
    sanitize_norm(nx, ny)
}

/// 计算战场网格 `(row, col)` 四角投影后的归一化轴对齐包围盒。
pub fn tile_box(
    layout: &ScreenLayout,
    grid: &GridSpec,
    row: u8,
    col: u8,
) -> Option<NormRect> {
    grid.validate().ok()?;
    if row >= grid.rows || col >= grid.cols {
        return None;
    }
    let u0 = col as f32 / grid.cols as f32;
    let u1 = (col as f32 + 1.0) / grid.cols as f32;
    let v0 = row as f32 / grid.rows as f32;
    let v1 = (row as f32 + 1.0) / grid.rows as f32;

    let corners = [
        grid.sample_viewport(u0, v0),
        grid.sample_viewport(u1, v0),
        grid.sample_viewport(u0, v1),
        grid.sample_viewport(u1, v1),
    ];

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (vx, vy) in corners {
        let (nx, ny) = layout.viewport_to_norm(vx, vy);
        let (sx, sy) = sanitize_norm(nx, ny)?;
        min_x = min_x.min(sx);
        min_y = min_y.min(sy);
        max_x = max_x.max(sx);
        max_y = max_y.max(sy);
    }
    if min_x < max_x && min_y < max_y {
        Some(NormRect {
            x0: min_x,
            y0: min_y,
            x1: max_x,
            y1: max_y,
        })
    } else {
        None
    }
}

/// 计算底部右锚定待部署槽位 `slot` 的归一化中心点。
pub fn dock_slot_center(
    layout: &ScreenLayout,
    dock: &DockSpec,
    slot: u8,
) -> Option<(f32, f32)> {
    dock.validate().ok()?;
    if slot >= dock.slot_count {
        return None;
    }
    let s = layout.scale;
    let act_right = (layout.act_x0 + layout.act_w) as f32;
    let act_bottom = (layout.act_y0 + layout.act_h) as f32;
    let step_s = dock.slot_width_s + dock.slot_gap_s;
    let right_px = act_right - (dock.right_margin_s + slot as f32 * step_s) * s;
    let cx = right_px - 0.5 * dock.slot_width_s * s;
    let cy = act_bottom - dock.bottom_center_s * s;
    let (nx, ny) = layout.px_to_norm(cx, cy);
    sanitize_norm(nx, ny)
}

/// 计算底部右锚定待部署槽位 `slot` 的归一化矩形框。
pub fn dock_slot_box(
    layout: &ScreenLayout,
    dock: &DockSpec,
    slot: u8,
) -> Option<NormRect> {
    dock.validate().ok()?;
    if slot >= dock.slot_count {
        return None;
    }
    let s = layout.scale;
    let act_right = (layout.act_x0 + layout.act_w) as f32;
    let act_bottom = (layout.act_y0 + layout.act_h) as f32;
    let step_s = dock.slot_width_s + dock.slot_gap_s;
    let right_px = act_right - (dock.right_margin_s + slot as f32 * step_s) * s;
    let left_px = right_px - dock.slot_width_s * s;
    let cy = act_bottom - dock.bottom_center_s * s;
    let half_h = 0.5 * dock.slot_height_s * s;
    let (x0, y0) = layout.px_to_norm(left_px, cy - half_h);
    let (x1, y1) = layout.px_to_norm(right_px, cy + half_h);
    let (x0, y0) = sanitize_norm(x0, y0)?;
    let (x1, y1) = sanitize_norm(x1, y1)?;
    if x0 < x1 && y0 < y1 {
        Some(NormRect { x0, y0, x1, y1 })
    } else {
        None
    }
}

/// 计算物理右锚定待部署槽位 `phys_slot`（`0..MAX_PHYS_DOCK_SLOTS`）的归一化中心点。
///
/// 为什么独立于 `dock_slot_center` 提供物理槽位版本：
/// - 既有 `dock_slot_center` 以 `dock.slot_count`（默认 8）作为边界检查，保持 V7/V11 逻辑槽位测试语义不变；
/// - 真机 9~12 人编队时低费先锋/狙击/快活位于 `phys_slot = 8..11`，需在有效视口左右边界内安全扩展至 12 槽，
///   并在 4:3/竖屏超出屏幕左缘时自动返回 `None` 停止扫描。
pub fn dock_slot_center_phys(
    layout: &ScreenLayout,
    dock: &DockSpec,
    phys_slot: u8,
) -> Option<(f32, f32)> {
    dock.validate().ok()?;
    if (phys_slot as usize) >= MAX_PHYS_DOCK_SLOTS {
        return None;
    }
    let s = layout.scale;
    let act_left = layout.act_x0 as f32;
    let act_right = (layout.act_x0 + layout.act_w) as f32;
    let act_bottom = (layout.act_y0 + layout.act_h) as f32;
    let step_s = dock.slot_width_s + dock.slot_gap_s;
    let right_px = act_right - (dock.right_margin_s + phys_slot as f32 * step_s) * s;
    let left_px = right_px - dock.slot_width_s * s;
    if !left_px.is_finite()
        || !right_px.is_finite()
        || left_px < act_left - 1.0
        || right_px > act_right + 1.0
    {
        return None;
    }
    let cx = right_px - 0.5 * dock.slot_width_s * s;
    let cy = act_bottom - dock.bottom_center_s * s;
    let (nx, ny) = layout.px_to_norm(cx, cy);
    sanitize_norm(nx, ny)
}

/// 计算物理右锚定待部署槽位 `phys_slot`（`0..MAX_PHYS_DOCK_SLOTS`）的归一化矩形框。
pub fn dock_slot_box_phys(
    layout: &ScreenLayout,
    dock: &DockSpec,
    phys_slot: u8,
) -> Option<NormRect> {
    dock.validate().ok()?;
    if (phys_slot as usize) >= MAX_PHYS_DOCK_SLOTS {
        return None;
    }
    let s = layout.scale;
    let act_left = layout.act_x0 as f32;
    let act_right = (layout.act_x0 + layout.act_w) as f32;
    let act_bottom = (layout.act_y0 + layout.act_h) as f32;
    let step_s = dock.slot_width_s + dock.slot_gap_s;
    let right_px = act_right - (dock.right_margin_s + phys_slot as f32 * step_s) * s;
    let left_px = right_px - dock.slot_width_s * s;
    if !left_px.is_finite()
        || !right_px.is_finite()
        || left_px < act_left - 1.0
        || right_px > act_right + 1.0
    {
        return None;
    }
    let left_clamped = left_px.max(act_left);
    let right_clamped = right_px.min(act_right);
    let cy = act_bottom - dock.bottom_center_s * s;
    let half_h = 0.5 * dock.slot_height_s * s;
    let (x0, y0) = layout.px_to_norm(left_clamped, cy - half_h);
    let (x1, y1) = layout.px_to_norm(right_clamped, cy + half_h);
    let (x0, y0) = sanitize_norm(x0, y0)?;
    let (x1, y1) = sanitize_norm(x1, y1)?;
    if x0 < x1 && y0 < y1 {
        Some(NormRect { x0, y0, x1, y1 })
    } else {
        None
    }
}

/// 在给定已校验格点中心的基础上叠加 Unity `s` 偏移，并对边缘格点收敛至安全触控边界内。
///
/// 为什么必须在 `.clamp()` 之前显式检查 `is_finite()`：
/// Rust 的 `f32::INFINITY.clamp(min, max)` 会静默返回边界值，若不前置拦截将掩盖数值溢出/非有限坐标。
fn offset_from_tile_safe(
    layout: &ScreenLayout,
    tile_xy: (f32, f32),
    dx_s: f32,
    dy_s: f32,
) -> Option<(f32, f32)> {
    let (tx, ty) = sanitize_norm(tile_xy.0, tile_xy.1)?;
    if !dx_s.is_finite() || !dy_s.is_finite() || !layout.scale.is_finite() {
        return None;
    }
    let nx_raw = tx + (dx_s * layout.scale) / layout.frame_w as f32;
    let ny_raw = ty + (dy_s * layout.scale) / layout.frame_h as f32;
    if !nx_raw.is_finite() || !ny_raw.is_finite() {
        return None;
    }
    let nx = nx_raw.clamp(SAFE_TOUCH_MIN, SAFE_TOUCH_MAX);
    let ny = ny_raw.clamp(SAFE_TOUCH_MIN, SAFE_TOUCH_MAX);
    sanitize_norm(nx, ny)
}

/// 计算已部署干员轮盘上的技能触发按钮坐标。
pub fn radial_skill_point(
    layout: &ScreenLayout,
    radial: &RadialSpec,
    tile_xy: (f32, f32),
) -> Option<(f32, f32)> {
    radial.validate().ok()?;
    offset_from_tile_safe(layout, tile_xy, radial.skill_dx_s, radial.skill_dy_s)
}

/// 计算已部署干员轮盘上的撤退按钮坐标。
pub fn radial_retreat_point(
    layout: &ScreenLayout,
    radial: &RadialSpec,
    tile_xy: (f32, f32),
) -> Option<(f32, f32)> {
    radial.validate().ok()?;
    offset_from_tile_safe(layout, tile_xy, radial.retreat_dx_s, radial.retreat_dy_s)
}

/// 计算轮盘按钮的可视化提示框（用于 `GhostOverlayHint.radial_target`）。
pub fn radial_target_box(
    layout: &ScreenLayout,
    radial: &RadialSpec,
    center_xy: (f32, f32),
) -> Option<NormRect> {
    radial.validate().ok()?;
    let (cx, cy) = sanitize_norm(center_xy.0, center_xy.1)?;
    if !layout.scale.is_finite() {
        return None;
    }
    let rx = (radial.button_radius_s * layout.scale) / layout.frame_w as f32;
    let ry = (radial.button_radius_s * layout.scale) / layout.frame_h as f32;
    let (x0_raw, y0_raw, x1_raw, y1_raw) = (cx - rx, cy - ry, cx + rx, cy + ry);
    if !x0_raw.is_finite() || !y0_raw.is_finite() || !x1_raw.is_finite() || !y1_raw.is_finite() {
        return None;
    }
    let x0 = x0_raw.clamp(0.0, 1.0);
    let y0 = y0_raw.clamp(0.0, 1.0);
    let x1 = x1_raw.clamp(0.0, 1.0);
    let y1 = y1_raw.clamp(0.0, 1.0);
    let (x0, y0) = sanitize_norm(x0, y0)?;
    let (x1, y1) = sanitize_norm(x1, y1)?;
    if x0 < x1 && y0 < y1 {
        Some(NormRect { x0, y0, x1, y1 })
    } else {
        None
    }
}

/// 计算部署干员落位后的四向划动终点坐标。
pub fn direction_drag_end(
    layout: &ScreenLayout,
    radial: &RadialSpec,
    tile_xy: (f32, f32),
    dir: CombatDirection,
) -> Option<(f32, f32)> {
    radial.validate().ok()?;
    let d = radial.dir_drag_s;
    let (dx_s, dy_s) = match dir {
        CombatDirection::Up => (0.0, -d),
        CombatDirection::Right => (d, 0.0),
        CombatDirection::Down => (0.0, d),
        CombatDirection::Left => (-d, 0.0),
    };
    offset_from_tile_safe(layout, tile_xy, dx_s, dy_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASPECT_CASES: [(&str, u32, u32, f32); 4] = [
        ("16:9", 1920, 1080, 1080.0),
        ("20:9", 2400, 1080, 1080.0),
        ("21.8:9 HyperOS", 2656, 1220, 1220.0),
        ("4:3", 1600, 1200, 900.0),
    ];

    #[test]
    fn unity_scale_matches_canvas_scaler_expand_across_aspects() {
        for (name, w, h, expected) in ASPECT_CASES {
            let s = unity_scale(w, h);
            assert!(
                (s - expected).abs() < 1e-3,
                "{name} ({w}x{h}): expected s={expected}, got {s}"
            );
        }
        assert_eq!(unity_scale(0, 1080), 0.0);
        assert_eq!(unity_scale(1920, 0), 0.0);
    }

    #[test]
    fn grid_projections_are_monotonic_trapezoidal_and_in_bounds_across_aspects_and_sizes() {
        let grids = [
            GridSpec::default_10x14(),
            GridSpec::with_dimensions(10, 16),
            GridSpec::with_dimensions(12, 16),
        ];
        for (name, w, h, _) in ASPECT_CASES {
            let layout = ScreenLayout::new(w, h).unwrap();
            for grid in grids {
                // 检查全格子中心与框体全部在 [0, 1] 内且中心严格位于框体内
                for r in 0..grid.rows {
                    let mut prev_x = -1.0f32;
                    for c in 0..grid.cols {
                        let (cx, cy) = tile_center(&layout, &grid, r, c)
                            .unwrap_or_else(|| panic!("{name} r={r} c={c} center failed"));
                        let bx = tile_box(&layout, &grid, r, c)
                            .unwrap_or_else(|| panic!("{name} r={r} c={c} box failed"));
                        assert!(cx > prev_x, "{name}: x must increase across cols");
                        assert!(bx.x0 <= cx && cx <= bx.x1);
                        assert!(bx.y0 <= cy && cy <= bx.y1);
                        assert!(bx.x0 >= 0.0 && bx.x1 <= 1.0);
                        assert!(bx.y0 >= 0.0 && bx.y1 <= 1.0);
                        prev_x = cx;
                    }
                }
                // 透视梯形校验：底部行格子宽度应大于顶部行格子宽度，且 y 单调递增
                let top_left = tile_box(&layout, &grid, 0, 0).unwrap();
                let bot_left = tile_box(&layout, &grid, grid.rows - 1, 0).unwrap();
                assert!(
                    (bot_left.x1 - bot_left.x0) > (top_left.x1 - top_left.x0),
                    "{name}: bottom tile should be wider than top tile in trapezoid"
                );
                assert!(bot_left.y0 > top_left.y1);

                // 越界行列返回 None
                assert!(tile_center(&layout, &grid, grid.rows, 0).is_none());
                assert!(tile_center(&layout, &grid, 0, grid.cols).is_none());
                assert!(tile_box(&layout, &grid, grid.rows, grid.cols).is_none());
            }
        }
    }

    #[test]
    fn dock_slots_stay_right_anchored_and_within_bounds_across_aspects() {
        let dock = DockSpec::default();
        for (name, w, h, _) in ASPECT_CASES {
            let layout = ScreenLayout::new(w, h).unwrap();
            let mut prev_cx = 2.0f32;
            for slot in 0..dock.slot_count {
                let (cx, cy) = dock_slot_center(&layout, &dock, slot)
                    .unwrap_or_else(|| panic!("{name} slot={slot} center failed"));
                let bx = dock_slot_box(&layout, &dock, slot)
                    .unwrap_or_else(|| panic!("{name} slot={slot} box failed"));
                assert!(cx < prev_cx, "{name}: slot 0 is rightmost and grows leftward");
                assert!(bx.x0 < cx && cx < bx.x1);
                assert!(bx.y0 < cy && cy < bx.y1);
                assert!(bx.x0 >= 0.0 && bx.x1 <= 1.0);
                assert!(bx.y0 >= 0.0 && bx.y1 <= 1.0);
                prev_cx = cx;
            }
            // 最右槽位右边缘在物理像素上距右边缘严格等于 right_margin_s * s
            let slot0 = dock_slot_box(&layout, &dock, 0).unwrap();
            let right_gap_px = (1.0 - slot0.x1) * w as f32;
            assert!(
                (right_gap_px - dock.right_margin_s * layout.scale).abs() < 1e-2,
                "{name}: right-anchor pixel margin mismatch"
            );
            assert!(dock_slot_center(&layout, &dock, dock.slot_count).is_none());
        }
    }

    #[test]
    fn radial_and_direction_vectors_orient_properly_and_stay_safe_at_edges() {
        let radial = RadialSpec::default();
        for (_, w, h, _) in ASPECT_CASES {
            let layout = ScreenLayout::new(w, h).unwrap();
            let center = (0.5, 0.5);
            let (sx, sy) = radial_skill_point(&layout, &radial, center).unwrap();
            let (rx, ry) = radial_retreat_point(&layout, &radial, center).unwrap();
            assert!(sx > center.0 && sy > center.1);
            assert!(rx < center.0 && ry < center.1);

            let up = direction_drag_end(&layout, &radial, center, CombatDirection::Up).unwrap();
            let right =
                direction_drag_end(&layout, &radial, center, CombatDirection::Right).unwrap();
            let down = direction_drag_end(&layout, &radial, center, CombatDirection::Down).unwrap();
            let left = direction_drag_end(&layout, &radial, center, CombatDirection::Left).unwrap();
            assert!(up.1 < center.1 && (up.0 - center.0).abs() < 1e-6);
            assert!(right.0 > center.0 && (right.1 - center.1).abs() < 1e-6);
            assert!(down.1 > center.1 && (down.0 - center.0).abs() < 1e-6);
            assert!(left.0 < center.0 && (left.1 - center.1).abs() < 1e-6);

            // 极端左上角边缘格划向左上方时仍收束在安全触控边界内
            let edge_up =
                direction_drag_end(&layout, &radial, (0.01, 0.01), CombatDirection::Up).unwrap();
            assert!(edge_up.1 >= SAFE_TOUCH_MIN && edge_up.1 <= SAFE_TOUCH_MAX);
        }
    }

    #[test]
    fn sanitize_norm_rejects_nan_inf_and_oob() {
        assert_eq!(sanitize_norm(0.0, 1.0), Some((0.0, 1.0)));
        assert_eq!(sanitize_norm(0.5, 0.5), Some((0.5, 0.5)));
        assert_eq!(sanitize_norm(f32::NAN, 0.5), None);
        assert_eq!(sanitize_norm(0.5, f32::INFINITY), None);
        assert_eq!(sanitize_norm(f32::NEG_INFINITY, 0.5), None);
        assert_eq!(sanitize_norm(-0.001, 0.5), None);
        assert_eq!(sanitize_norm(0.5, 1.001), None);
    }

    #[test]
    fn portrait_layout_keeps_viewport_inside_frame_and_inf_rejected_before_clamp() {
        // 竖屏 1080x2400：unity_scale = min(2400, 1080 * 9/16) = 607.5，保证 vp_w <= fw && vp_h <= fh
        let portrait = ScreenLayout::new(1080, 2400).unwrap();
        assert!((portrait.scale - 607.5).abs() < 1e-3);
        assert!(portrait.vp_w <= portrait.frame_w as f32 + 1e-3);
        assert!(portrait.vp_h <= portrait.frame_h as f32 + 1e-3);
        assert!(portrait.vp_x0 >= -1e-4 && portrait.vp_y0 >= -1e-4);

        let grid = GridSpec::default_10x14();
        let dock = DockSpec::default();
        assert!(tile_center(&portrait, &grid, 0, 0).is_some());
        assert!(tile_center(&portrait, &grid, 9, 13).is_some());
        for slot in 0..dock.slot_count {
            assert!(dock_slot_box(&portrait, &dock, slot).is_some());
        }

        // ±Inf 必须在 clamp 之前被拒绝，绝不能静默 clamp 成有效边界坐标
        let radial = RadialSpec::default();
        for bad_scale in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut bad_layout = ScreenLayout::new(1920, 1080).unwrap();
            bad_layout.scale = bad_scale;
            assert!(radial_skill_point(&bad_layout, &radial, (0.5, 0.5)).is_none());
            assert!(radial_retreat_point(&bad_layout, &radial, (0.5, 0.5)).is_none());
            assert!(
                direction_drag_end(&bad_layout, &radial, (0.5, 0.5), CombatDirection::Right)
                    .is_none()
            );
            assert!(radial_target_box(&bad_layout, &radial, (0.5, 0.5)).is_none());
        }
    }

    #[test]
    fn dock_slot_phys_scans_up_to_12_cards_and_clamps_narrow_aspects() {
        let dock = DockSpec::default();
        assert_eq!(dock.slot_count, 8);

        // 20:9 真机（2400×1080）：全部 12 张物理卡槽必须位于画面内且严格自右向左单调递减
        let wide = ScreenLayout::new(2400, 1080).unwrap();
        let mut prev_cx = 2.0f32;
        for p in 0..MAX_PHYS_DOCK_SLOTS as u8 {
            let (cx, cy) = dock_slot_center_phys(&wide, &dock, p)
                .unwrap_or_else(|| panic!("2400x1080 phys slot {p} center must be Some"));
            let bx = dock_slot_box_phys(&wide, &dock, p)
                .unwrap_or_else(|| panic!("2400x1080 phys slot {p} box must be Some"));
            assert!(cx < prev_cx, "phys slot {p} must shift strictly leftward");
            assert!(bx.x0 < cx && cx < bx.x1);
            assert!(bx.y0 < cy && cy < bx.y1);
            assert!(bx.x0 >= 0.0 && bx.x1 <= 1.0);
            if p < dock.slot_count {
                // 0..8 必须与既有 dock_slot_box / dock_slot_center 像素完全一致
                assert_eq!(bx, dock_slot_box(&wide, &dock, p).unwrap());
                assert_eq!((cx, cy), dock_slot_center(&wide, &dock, p).unwrap());
            }
            prev_cx = cx;
        }
        assert!(dock_slot_box_phys(&wide, &dock, MAX_PHYS_DOCK_SLOTS as u8).is_none());
        assert!(dock_slot_center_phys(&wide, &dock, MAX_PHYS_DOCK_SLOTS as u8).is_none());

        // 4:3 平板（1600×1200）与竖屏（1080×2400）：超左边缘的高编号卡槽必须安全返回 None（绝不越界）
        for (w, h) in [(1600u32, 1200u32), (1080, 2400)] {
            let narrow = ScreenLayout::new(w, h).unwrap();
            let mut valid_count = 0usize;
            for p in 0..MAX_PHYS_DOCK_SLOTS as u8 {
                match dock_slot_box_phys(&narrow, &dock, p) {
                    Some(bx) => {
                        assert!(bx.x0 >= 0.0 && bx.x1 <= 1.0);
                        assert!(dock_slot_center_phys(&narrow, &dock, p).is_some());
                        valid_count += 1;
                    }
                    None => {
                        assert!(dock_slot_center_phys(&narrow, &dock, p).is_none());
                    }
                }
            }
            assert!(valid_count >= 8 && valid_count < MAX_PHYS_DOCK_SLOTS);
        }
    }
}

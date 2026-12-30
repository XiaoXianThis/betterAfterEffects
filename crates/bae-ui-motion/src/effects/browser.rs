//! The Effects & Presets panel: a search field and AE's effect categories as
//! a tree (sorted by their localized names like AE). A click selects an effect
//! or preset, the arrow keys move the selection (Left / Right close and open
//! its category). Double-click an effect to apply it to the selected layers,
//! or drag it onto a layer in the timeline or the composition viewer.
//! Effects BAE does not implement are greyed.

use crate::presets::{IndexedPreset, PresetIndex, PresetSource};
use bae_model::ColdSort as _;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use bae_ui::a11y::Accessible as _;
use bae_ui::icons::{self, Icon};
use bae_ui::theme::{self, color};
use bae_ui::widgets;
use bae_ui::{Invocation, Panel, PanelContext, TabInfo, tr};
use egui::{Align2, Color32, Rect, Sense, Stroke, Ui, Vec2, pos2, vec2};

/// AE 26 Effects & Presets row height: 18 pt body over a 1 pt separator rule.
const ROW_H: f32 = 19.0;
/// Per-level tree indentation (points).
const TREE_INDENT: f32 = 14.0;

use super::EffectDrag;
use crate::actions;
use crate::common;

/// The Effects & Presets panel.
#[derive(Default)]
pub struct EffectsPanel {
    search: String,
    /// Expanded categories (English names); a search expands every match.
    open: HashSet<String>,
    options: Options,
    selection: Option<Selection>,
    /// Selectable rows as last drawn, in order, with the category each is in.
    rows: Vec<(Selection, Option<String>)>,
    /// Arrow keys since the last draw: rows to move by, and close (-) or
    /// open (+) the selection's category.
    step: i32,
    fold: i32,
    /// Scroll the selection into view.
    reveal: bool,
    #[cfg(test)]
    pub(super) last_search: Option<Rect>,
}

/// A row of the list.
type Rows = Vec<(Selection, Option<String>)>;

#[derive(Clone, PartialEq, Eq)]
enum Selection {
    Effect(String),
    Preset(Arc<std::path::Path>),
    Builtin(&'static str),
}

impl Selection {
    fn location<'a>(
        &'a self,
        installed: Option<&'a super::manager::Installed>,
    ) -> Option<&'a std::path::Path> {
        match self {
            Self::Builtin(_) => None,
            Self::Preset(path) => Some(path),
            Self::Effect(name) => installed?.location(name),
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Grouping {
    #[default]
    Categories,
    Folders,
    Alphabetical,
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Options {
    show_effects: bool,
    show_presets: bool,
    all_depths: bool,
    gpu_only: bool,
    grouping: Grouping,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            show_effects: true,
            show_presets: true,
            all_depths: true,
            gpu_only: false,
            grouping: Grouping::Categories,
        }
    }
}

const FOLDERS: &str = if cfg!(windows) {
    "Explorer Folders"
} else {
    "Finder Folders"
};
const REVEAL: &str = if cfg!(windows) {
    "Reveal in Explorer"
} else {
    "Reveal in Finder"
};

/// The Animation menu omits the ellipsis in Chinese. The panel menu includes it in both languages.
pub(super) fn save_preset_title() -> String {
    format!("{}...", tr("Save Animation Preset"))
}

impl Options {
    fn accepts(&self, capabilities: u8, depth: u8) -> bool {
        self.show_effects
            && (!self.gpu_only || capabilities & 8 != 0)
            && (depth == 1 || self.all_depths || capabilities & depth != 0)
    }
}

/// The project's color depth as an effect capability bit.
fn project_depth(stage: &bae_model::Stage) -> u8 {
    match bae_motion::project_settings::bit_depth(stage) {
        8 => 1,
        32 => 4,
        _ => 2,
    }
}

/// Paint the bottom rule shared by every row in the Effects & Presets list.
fn paint_row_rule(ui: &Ui, rect: Rect) {
    ui.painter().hline(
        rect.x_range(),
        rect.bottom() - 0.5,
        Stroke::new(1.0, color::SEPARATOR),
    );
}

/// AE 26 bit-depth badge (`32` or `16`) drawn before an effect name.
fn paint_depth_badge(ui: &Ui, left: f32, cy: f32, tag: &str, fill: Color32, bg: Color32) {
    let badge = Rect::from_min_size(pos2(left, cy - 5.5), vec2(14.0, 11.0));
    ui.painter().rect_filled(badge, 1.5, fill);
    let font = theme::bold(ui.ctx(), 8.5).unwrap_or_else(|| theme::font(8.5));
    ui.painter()
        .text(badge.center(), Align2::CENTER_CENTER, tag, font, bg);
}

/// Multi-line tooltip for the right-hand `(i)` info icon on an effect row.
fn effect_info_tooltip(row: &Row, implemented: bool) -> String {
    let mut depths = Vec::new();
    if row.capabilities & 1 != 0 {
        depths.push("8");
    }
    if row.capabilities & 2 != 0 {
        depths.push("16");
    }
    if row.capabilities & 4 != 0 {
        depths.push("32");
    }
    let mut lines = vec![format!("{} ({})", row.name, row.match_name)];
    if !depths.is_empty() {
        lines.push(format!("{}: {} bpc", tr("Color depth"), depths.join(" / ")));
    }
    if row.capabilities & 8 != 0 {
        lines.push(tr("GPU Accelerated").to_owned());
    }
    if !implemented {
        lines.push(tr("Not available in BAE yet").to_owned());
    }
    lines.join("\n")
}

impl EffectsPanel {
    /// A full-width collapsible category or folder row (AE 26 look).
    fn tree_folder_row(
        &mut self,
        ui: &mut Ui,
        key: &str,
        label: &str,
        depth: usize,
        searching: bool,
    ) -> bool {
        let mut open = searching || self.open.contains(key);
        let avail = ui.available_width().max(1.0);
        let (rect, resp) = ui.allocate_exact_size(vec2(avail, ROW_H), Sense::click());
        let resp = resp.labeled_toggle(egui::WidgetType::CollapsingHeader, label, open);
        if ui.is_rect_visible(rect) {
            if resp.hovered() {
                ui.painter().rect_filled(rect, 0.0, color::HOVER);
            }
            paint_row_rule(ui, rect);
            let cy = rect.center().y;
            let chev_x = rect.left() + 10.0 + depth as f32 * TREE_INDENT;
            let chev = Rect::from_center_size(pos2(chev_x, cy), Vec2::splat(12.0));
            let icon = if open {
                Icon::ChevronDown
            } else {
                Icon::ChevronRight
            };
            let chev_ink = if resp.hovered() {
                color::TEXT_STRONG
            } else {
                color::ICON
            };
            icons::paint(ui.painter(), chev, icon, chev_ink);
            let text_x = chev_x + 8.0;
            widgets::clipped_text(
                ui.painter(),
                pos2(text_x, cy),
                label,
                theme::body(),
                color::TEXT,
                (rect.right() - text_x - 6.0).max(0.0),
            );
        }
        if !searching && resp.clicked() {
            open = !open;
            if open {
                self.open.insert(key.to_owned());
            } else {
                self.open.remove(key);
            }
        }
        searching || open
    }

    /// A full-width preset leaf row with selection, hover, drag and bottom rule.
    fn preset_leaf_row(
        &self,
        ui: &mut Ui,
        label: &str,
        depth: usize,
        selected: bool,
        search_id: egui::Id,
    ) -> egui::Response {
        let avail = ui.available_width().max(1.0);
        let (rect, resp) = ui.allocate_exact_size(vec2(avail, ROW_H), Sense::click_and_drag());
        let resp = resp.labeled_toggle(egui::WidgetType::SelectableLabel, label, selected);
        if ui.is_rect_visible(rect) {
            if selected {
                ui.painter().rect_filled(rect, 0.0, color::ROW_SELECTED);
            } else if resp.hovered() {
                ui.painter().rect_filled(rect, 0.0, color::HOVER);
            }
            paint_row_rule(ui, rect);
            let text_x = rect.left() + 18.0 + depth as f32 * TREE_INDENT;
            let ink = if selected {
                color::TEXT_STRONG
            } else {
                color::TEXT
            };
            widgets::clipped_text(
                ui.painter(),
                pos2(text_x, rect.center().y),
                label,
                theme::body(),
                ink,
                (rect.right() - text_x - 6.0).max(0.0),
            );
        }
        if resp.clicked() || resp.drag_started() {
            ui.memory_mut(|m| m.surrender_focus(search_id));
        }
        resp
    }

    #[allow(clippy::too_many_arguments)]
    fn builtin_folders(
        &mut self,
        ui: &mut Ui,
        recipes: &'static [crate::presets::builtins::Recipe],
        prefix: &str,
        depth: usize,
        query: &str,
        search_id: egui::Id,
        apply: &mut Option<(PresetSource, crate::presets::Parts)>,
        rows: &mut Rows,
    ) {
        let segment = |r: &crate::presets::builtins::Recipe| {
            r.folder[prefix.len()..].split('/').next().unwrap_or("")
        };
        for group in recipes.chunk_by(|a, b| segment(a) == segment(b)) {
            let folder = segment(&group[0]);
            let path = format!("{prefix}{folder}");
            let matches = |name: &str| {
                name.to_lowercase().contains(query) || tr(name).to_lowercase().contains(query)
            };
            if !group
                .iter()
                .any(|r| matches(r.name) || r.folder.split('/').any(matches))
            {
                continue;
            }
            if self.tree_folder_row(
                ui,
                &format!("presets/{path}"),
                tr(folder),
                depth,
                !query.is_empty(),
            ) {
                if group[0].folder != path {
                    self.builtin_folders(
                        ui,
                        group,
                        &format!("{path}/"),
                        depth + 1,
                        query,
                        search_id,
                        apply,
                        rows,
                    );
                } else {
                    for r in group
                        .iter()
                        .filter(|r| matches(r.name) || r.folder.split('/').any(matches))
                    {
                        let selected =
                            matches!(self.selection, Some(Selection::Builtin(n)) if n == r.name);
                        let resp =
                            self.preset_leaf_row(ui, tr(r.name), depth + 1, selected, search_id);
                        self.reveal_if(selected, &resp);
                        rows.push((Selection::Builtin(r.name), None));
                        if resp.clicked() {
                            self.selection = Some(Selection::Builtin(r.name));
                        }
                        crate::drag_feedback::source(
                            &resp,
                            || crate::drag_feedback::Ghost::of(&resp, 1),
                            || {
                                EffectDrag::Preset(
                                    PresetSource::Builtin(r.name.into()),
                                    vec![r.build()].into(),
                                )
                            },
                        );
                        if bae_ui::clicks::double_clicked(&resp) {
                            *apply = Some((
                                PresetSource::Builtin(r.name.into()),
                                vec![r.build()].into(),
                            ));
                        }
                    }
                }
            }
        }
    }

    /// The preset files in folder `below` ("" at the top) of `entries`, which
    /// are in folder order, its folders first. `key` names the list among the
    /// panel's open folders.
    #[allow(clippy::too_many_arguments)]
    fn preset_files(
        &mut self,
        ui: &mut Ui,
        key: &str,
        entries: &[IndexedPreset],
        below: &str,
        depth: usize,
        query: &str,
        search_id: egui::Id,
        apply: &mut Option<(PresetSource, crate::presets::Parts)>,
        rows: &mut Rows,
    ) {
        let here = entries.iter().take_while(|e| e.folder == below).count();
        let (files, deeper) = entries.split_at(here);
        let start = if below.is_empty() { 0 } else { below.len() + 1 };
        let folder = |e: &IndexedPreset| -> String {
            let rest = e.folder.get(start..).unwrap_or_default();
            rest.split('/').next().unwrap_or_default().to_owned()
        };
        for group in deeper.chunk_by(|a, b| folder(a) == folder(b)) {
            if !group.iter().any(|e| preset_matches(e, query)) {
                continue;
            }
            let name = folder(&group[0]);
            let path = format!("{}{name}", &group[0].folder[..start]);
            let id = format!("{key}/{path}");
            if self.tree_folder_row(ui, &id, &name, depth, !query.is_empty()) {
                self.preset_files(
                    ui,
                    key,
                    group,
                    &path,
                    depth + 1,
                    query,
                    search_id,
                    apply,
                    rows,
                );
            }
        }
        let files: Vec<_> = files.iter().filter(|e| preset_matches(e, query)).collect();
        // Rows out of sight only take their room: there can be thousands.
        let (height, gap) = (ui.spacing().interact_size.y, ui.spacing().item_spacing.y);
        let (top, seen) = (ui.cursor().top(), ui.clip_rect());
        let at = |y: f32| (((y - top) / (height + gap)).max(0.0) as usize).min(files.len());
        let shown = match self.reveal {
            true => 0..files.len(),
            false => at(seen.top())..(at(seen.bottom()) + 1).min(files.len()),
        };
        let room = |ui: &mut Ui, rows: usize| {
            if rows > 0 {
                ui.allocate_space(vec2(1.0, (height + gap) * rows as f32 - gap));
                // (The rows in sight are the same ones wherever the list is.)
                ui.skip_ahead_auto_ids(rows - 1);
            }
        };
        for (i, entry) in files.iter().enumerate() {
            if i == 0 {
                room(ui, shown.start);
            }
            if i == shown.end {
                room(ui, files.len() - shown.end);
            }
            if !shown.contains(&i) {
                rows.push((Selection::Preset(entry.path.clone()), None));
                continue;
            }
            let selected =
                matches!(&self.selection, Some(Selection::Preset(p)) if *p == entry.path);
            let resp = self.preset_leaf_row(ui, &entry.name, depth, selected, search_id);
            self.reveal_if(selected, &resp);
            rows.push((Selection::Preset(entry.path.clone()), None));
            crate::drag_feedback::source(
                &resp,
                || crate::drag_feedback::Ghost::of(&resp, 1),
                || EffectDrag::Preset(entry.source(), entry.parts()),
            );
            if resp.clicked() {
                self.selection = Some(Selection::Preset(entry.path.clone()));
            }
            if bae_ui::clicks::double_clicked(&resp) {
                *apply = Some((entry.source(), entry.parts()));
            }
        }
    }

    /// The arrow keys pressed since the last draw.
    fn navigate(&mut self) {
        let at = self
            .selection
            .as_ref()
            .and_then(|s| self.rows.iter().position(|(r, _)| r == s));
        if self.step != 0 && !self.rows.is_empty() {
            let last = self.rows.len() as i32 - 1;
            let next = match at {
                Some(i) => (i as i32 + self.step).clamp(0, last),
                None if self.step > 0 => 0,
                None => last,
            };
            self.selection = Some(self.rows[next as usize].0.clone());
            self.reveal = true;
        }
        if self.fold != 0
            && let Some(category) = at.and_then(|i| self.rows[i].1.clone())
        {
            if self.fold > 0 {
                self.open.insert(category);
            } else {
                self.open.remove(&category);
            }
        }
        (self.step, self.fold) = (0, 0);
    }

    fn reveal_if(&mut self, selected: bool, row: &egui::Response) {
        if selected && self.reveal {
            row.scroll_to_me(None);
            self.reveal = false;
        }
    }

    pub(super) fn restore(state: Option<&serde_json::Value>) -> Self {
        Self {
            options: state
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or_default(),
            ..Self::default()
        }
    }
}

/// Whether a search finds `preset`: by its name or a folder it is in.
fn preset_matches(preset: &IndexedPreset, query: &str) -> bool {
    query.is_empty() || preset.find.contains(query)
}

/// Category key of the user presets (AE lists it first).
const PRESETS: &str = "* Animation Presets";

/// The rows of the registered effects the AE directory does not list:
/// plugins' (with or without a category) and BAE's own. Pseudo effects come
/// with the projects that use them (AE lists only its own and the user's
/// PresetEffects.xml), and AE's preset controls only with presets: no list
/// shows either, nor plug-in effects whose makers took them out of use.
fn registry_rows(defs: &bae_app::Registry<bae_model::EffectDef>) -> Vec<Row> {
    let catalogued: HashSet<_> = super::directory().iter().map(|e| e.match_name).collect();
    defs.snapshot()
        .iter()
        .map(|entry| entry.item())
        .filter(|def| {
            !catalogued.contains(def.match_name.as_str())
                && def.category != bae_model::effect::UNLISTED
                && !bae_model::effect::is_pseudo(&def.match_name)
                && !bae_effects::is_preset_control(&def.match_name)
        })
        .map(|def| Row {
            match_name: def.match_name.clone(),
            name: tr(&def.name).to_owned(),
            category: super::listed_category(&def.category).to_owned(),
            folder: def
                .plugin
                .as_ref()
                .map_or_else(|| "Built-in Effects".into(), |p| p.id.clone()),
            capabilities: 7 | if def.gpu { 8 } else { 0 },
            extra: def.name.clone(),
        })
        .collect()
}

/// One effect row: an AE effect or a registered effect AE does not have.
struct Row {
    match_name: String,
    /// Shown name.
    name: String,
    /// Category (English key).
    category: String,
    folder: String,
    capabilities: u8,
    /// The other language's name (search matches both).
    extra: String,
}

impl Row {
    fn matches(&self, query: &str) -> bool {
        query.is_empty()
            || self.name.to_lowercase().contains(query)
            || self.extra.to_lowercase().contains(query)
            || self.match_name.to_lowercase().contains(query)
    }
}

/// How far the lines about scripts keep from the edges of the panel.
const EDGE: f32 = 6.0;

/// The way to more effects and presets than there are here.
#[cfg(feature = "upstream-market")]
const MARKET: &str = "Find More in the Plug-in Market...";

/// The market, with what was looked for here.
#[cfg(feature = "upstream-market")]
fn open_market(cx: &mut PanelContext<'_>, search: &str) {
    let bae_ui::Invocation { id, mut params } = bae_ui::Invocation::plugin_market();
    if !search.trim().is_empty() {
        params["search"] = search.trim().into();
    }
    cx.invoke_with(&id, params);
}

/// A script or a project template of a plug-in. They are not in this list, and are looked for here
/// all the same: a line says where they are.
#[derive(Clone, Debug)]
pub struct PluggedTool {
    /// As it is shown.
    pub name: String,
    /// All it is found by.
    pub find: String,
    /// `Script: Animation > Script Tools`.
    pub place: String,
    /// What the button beside it is called, and does.
    pub button: String,
    pub does: Invocation,
}

/// Finds them in the plug-ins that are loaded (an app resource).
pub struct PluggedTools(pub Box<dyn Fn() -> Vec<PluggedTool> + Send + Sync>);

impl Panel for EffectsPanel {
    fn tab(&self, _cx: &PanelContext<'_>) -> TabInfo {
        TabInfo::new(tr("Effects & Presets"))
    }

    fn search(&mut self, text: &str) {
        self.search = text.to_owned();
        // (Whatever was hidden before, it is to be seen.)
        self.options = Options {
            grouping: self.options.grouping,
            ..Options::default()
        };
    }

    fn on_action(&mut self, action: &Invocation, cx: &mut PanelContext<'_>) -> bool {
        // The arrow keys move the selection here, not the selected layers (AE).
        if action.id == crate::tools::ids::NUDGE {
            let step = |k: &str| {
                action
                    .params
                    .get(k)
                    .and_then(|v| v.as_f64())
                    .map_or(0, |v| v.signum() as i32)
            };
            self.step += step("dy");
            self.fold += step("dx");
            return true;
        }
        let session = common::session(cx.resources);
        actions::handle(action, cx, &session)
    }

    fn save_state(&self) -> Option<serde_json::Value> {
        Some(serde_json::to_value(&self.options).unwrap())
    }

    fn menu(&mut self, ui: &mut Ui, cx: &mut PanelContext<'_>) {
        let session = common::session(cx.resources);
        let can_save = crate::presets::save::can_save(cx.stage, &session);
        if ui
            .add_enabled(can_save, egui::Button::new(save_preset_title()))
            .clicked()
        {
            ui.close();
            cx.invoke(actions::ids::SAVE_PRESET);
        }
        if ui.button(tr("Browse Presets...")).clicked() {
            ui.close();
            crate::presets::browse(cx, &session);
        }
        ui.separator();
        for (value, label) in [
            (Grouping::Categories, "Categories"),
            (Grouping::Folders, FOLDERS),
            (Grouping::Alphabetical, "Alphabetical"),
        ] {
            if ui
                .radio_value(&mut self.options.grouping, value, tr(label))
                .clicked()
            {
                ui.close();
            }
        }
        ui.separator();
        let at_eight_bpc = project_depth(cx.stage) == 1;
        let mut all_depths = at_eight_bpc || self.options.all_depths;
        if ui
            .add_enabled(
                !at_eight_bpc,
                egui::Checkbox::new(&mut all_depths, tr("Show Effects for All Color Depths")),
            )
            .changed()
        {
            self.options.all_depths = all_depths;
        }
        ui.checkbox(
            &mut self.options.gpu_only,
            tr("Show GPU Capable Effects Only"),
        );
        ui.checkbox(&mut self.options.show_effects, tr("Show Effects"));
        ui.checkbox(&mut self.options.show_presets, tr("Show Animation Presets"));
        ui.separator();
        let path = self
            .selection
            .as_ref()
            .and_then(|s| s.location(cx.resources.get::<super::manager::Installed>()));
        if ui
            .add_enabled(path.is_some(), egui::Button::new(tr(REVEAL)))
            .clicked()
            && let Some(path) = path
        {
            bae_platform::reveal(path);
            ui.close();
        }
        if ui.button(tr("Refresh List")).clicked() {
            if let Some(index) = cx.resources.get::<Arc<PresetIndex>>() {
                index.refresh(true);
            }
            ui.close();
        }
        ui.separator();
        if ui.button(tr("Manage Effects...")).clicked() {
            super::manager::open(cx);
            ui.close();
        }
        #[cfg(feature = "upstream-market")]
        if ui.button(tr(MARKET)).clicked() {
            open_market(cx, &self.search);
            ui.close();
        }
    }

    fn ui(&mut self, ui: &mut Ui, cx: &mut PanelContext<'_>) {
        self.navigate();
        // Browse Presets…: the presets folder open, on top, unfiltered.
        let browse = std::mem::take(&mut common::session(cx.resources).lock().browse_presets);
        if browse {
            self.search.clear();
            self.options.show_presets = true;
            self.open.insert(PRESETS.to_owned());
        }
        ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
        ui.add_space(4.0);
        // (The same field whatever becomes of the panel around it: one that begins to scroll
        // gives what is in it other ids, and who types would lose the keyboard.)
        let search_field_id = egui::Id::new(("effects & presets search", cx.panel.as_str()));
        let search_resp = ui
            .horizontal(|ui| {
                ui.add_space(6.0);
                widgets::search_field_with_id(
                    ui,
                    search_field_id,
                    &mut self.search,
                    (ui.available_width() - 12.0).max(40.0),
                )
            })
            .inner;
        let search_id = search_resp.id;
        #[cfg(test)]
        {
            self.last_search = Some(search_resp.rect);
        }
        ui.add_space(4.0);
        let sep_y = ui.cursor().top();
        ui.painter().hline(
            ui.max_rect().x_range(),
            sep_y + 0.5,
            Stroke::new(1.0, color::SEPARATOR),
        );
        ui.add_space(1.0);
        let list_area = ui.available_rect_before_wrap();
        let registries = super::registries(cx.resources);
        let implemented = |m: &str| registries.as_ref().is_some_and(|r| r.def(m).is_some());
        // AE's effects, plus registered effects AE does not have (plugins)
        // under their own category; availability is read from the registry
        // every frame, so effects loaded or unloaded later show at once.
        let manager = cx.resources.get::<super::manager::Installed>();
        let mut rows: Vec<Row> = super::directory()
            .iter()
            .filter(|e| !manager.is_some_and(|m| m.disabled(e.match_name)))
            .map(|e| Row {
                match_name: e.match_name.to_owned(),
                name: tr(e.name).to_owned(),
                category: e.category.to_owned(),
                folder: "Built-in Effects".into(),
                capabilities: e.capabilities,
                extra: format!("{} {}", e.name, e.name_zh),
            })
            .collect();
        if let Some(r) = &registries {
            rows.extend(registry_rows(&r.defs));
        }
        let query = self.search.trim().to_lowercase();
        let depth = project_depth(cx.stage);
        rows.retain(|r| r.matches(&query) && self.options.accepts(r.capabilities, depth));
        let ((presets, users), ae) = cx
            .resources
            .get::<Arc<PresetIndex>>()
            .map(|index| {
                if self.options.show_presets {
                    index.refresh(false);
                }
                (index.listed(), index.ae())
            })
            .unwrap_or_default();
        if let Some(Selection::Preset(selected)) = &self.selection
            && !presets
                .iter()
                .chain(ae.iter().flat_map(|ae| ae.entries.iter()))
                .any(|entry| entry.path == *selected)
        {
            self.selection = None;
        }
        // Categories sorted by their shown names (AE sorts by localized name).
        let mut by_category: BTreeMap<String, (String, Vec<Row>)> = BTreeMap::new();
        for row in rows {
            let group = match self.options.grouping {
                Grouping::Categories => &row.category,
                Grouping::Folders => &row.folder,
                Grouping::Alphabetical => "",
            };
            by_category
                .entry(tr(group).to_owned())
                .or_insert_with(|| (group.to_owned(), Vec::new()))
                .1
                .push(row);
        }
        let searching = !query.is_empty();
        let mut apply: Option<String> = None;
        let mut apply_preset = None;
        #[cfg(feature = "upstream-market")]
        let mut market = false;
        let tools = cx.resources.get::<PluggedTools>();
        let tools = tools.filter(|_| searching).map(|tools| (tools.0)());
        let mut tool = None;
        let mut list: Rows = Vec::new();
        let mut scroll = egui::ScrollArea::vertical().auto_shrink([false, false]);
        if browse {
            scroll = scroll.vertical_scroll_offset(0.0);
        }
        scroll.show(ui, |ui| {
            ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
            // * Animation Presets first, as in AE.
            if self.options.show_presets
                && self.tree_folder_row(ui, PRESETS, tr(PRESETS), 0, searching)
            {
                // The presets that come with the After Effects
                // installed here, in its folders.
                for ae in ae.iter() {
                    let key = format!("presets/ae/{}", ae.app);
                    if ae.entries.iter().any(|e| preset_matches(e, &query))
                        && self.tree_folder_row(ui, &key, &ae.app, 1, searching)
                    {
                        self.preset_files(
                            ui,
                            &key,
                            &ae.entries,
                            "",
                            2,
                            &query,
                            search_id,
                            &mut apply_preset,
                            &mut list,
                        );
                    }
                }
                self.builtin_folders(
                    ui,
                    crate::presets::builtins::LIBRARY,
                    "",
                    1,
                    &query,
                    search_id,
                    &mut apply_preset,
                    &mut list,
                );
                // A folder for each plug-in, called as it is.
                let (users, plugged) = presets.split_at(users.min(presets.len()));
                self.preset_files(
                    ui,
                    "presets/plugged",
                    plugged,
                    "",
                    1,
                    &query,
                    search_id,
                    &mut apply_preset,
                    &mut list,
                );
                if self.tree_folder_row(ui, "presets/user", tr("User Presets"), 1, searching) {
                    self.preset_files(
                        ui,
                        "presets/user",
                        users,
                        "",
                        2,
                        &query,
                        search_id,
                        &mut apply_preset,
                        &mut list,
                    );
                }
            }
            let grouped = self.options.grouping != Grouping::Alphabetical;
            for (shown, (category, mut effects)) in by_category {
                if grouped && !self.tree_folder_row(ui, &category, &shown, 0, searching) {
                    continue;
                }
                effects.cold_sort_by(|a, b| a.name.cmp(&b.name));
                for e in effects {
                    let can = implemented(&e.match_name);
                    let selected = can
                        && matches!(&self.selection, Some(Selection::Effect(m)) if *m == e.match_name);
                    let avail = ui.available_width().max(1.0);
                    let (rect, _) = ui.allocate_exact_size(vec2(avail, ROW_H), Sense::hover());
                    let id = ui.id().with(("effect_row", &e.match_name));
                    let info_center = pos2(rect.right() - 12.0, rect.center().y);
                    let info_rect = Rect::from_center_size(info_center, vec2(16.0, ROW_H));
                    let body_rect = Rect::from_min_max(
                        rect.min,
                        pos2((info_rect.left() - 2.0).max(rect.left()), rect.bottom()),
                    );
                    let body_resp = if can {
                        ui.interact(body_rect, id, Sense::click_and_drag())
                            .labeled_toggle(egui::WidgetType::SelectableLabel, &e.name, selected)
                    } else {
                        ui.interact(body_rect, id, Sense::hover())
                            .labeled(egui::WidgetType::Label, &e.name)
                            .on_hover_text(tr("Not available in BAE yet"))
                    };
                    let info_resp = ui
                        .interact(info_rect, id.with("info"), Sense::hover())
                        .labeled(egui::WidgetType::Button, tr("Effect Info"))
                        .on_hover_text(effect_info_tooltip(&e, can));
                    if ui.is_rect_visible(rect) {
                        let row_bg = if selected {
                            ui.painter().rect_filled(rect, 0.0, color::ROW_SELECTED);
                            color::ROW_SELECTED
                        } else if can && body_resp.hovered() {
                            ui.painter().rect_filled(rect, 0.0, color::HOVER);
                            color::HOVER
                        } else {
                            color::PANEL
                        };
                        paint_row_rule(ui, rect);
                        let cy = rect.center().y;
                        let badge_left = rect.left() + if grouped { 36.0 } else { 8.0 };
                        let badge_fill = if can {
                            color::ICON
                        } else {
                            color::TEXT_DISABLED
                        };
                        let depth_tag = if e.capabilities & 4 != 0 {
                            Some("32")
                        } else if e.capabilities & 2 != 0 {
                            Some("16")
                        } else {
                            None
                        };
                        if let Some(tag) = depth_tag {
                            paint_depth_badge(ui, badge_left, cy, tag, badge_fill, row_bg);
                        }
                        let has_gpu = e.capabilities & 8 != 0;
                        if has_gpu {
                            let gpu_rect = Rect::from_center_size(
                                pos2(badge_left + 21.0, cy),
                                Vec2::splat(12.0),
                            );
                            icons::paint(ui.painter(), gpu_rect, Icon::GpuAccelerated, badge_fill);
                        }
                        let text_x = if has_gpu {
                            badge_left + 30.0
                        } else {
                            badge_left + 19.0
                        };
                        let text_ink = if !can {
                            color::TEXT_DISABLED
                        } else if selected {
                            color::TEXT_STRONG
                        } else {
                            color::TEXT
                        };
                        widgets::clipped_text(
                            ui.painter(),
                            pos2(text_x, cy),
                            &e.name,
                            theme::body(),
                            text_ink,
                            (info_rect.left() - text_x - 4.0).max(0.0),
                        );
                        let info_ink = if info_resp.hovered() {
                            color::TEXT_STRONG
                        } else if can {
                            color::ICON
                        } else {
                            color::TEXT_DISABLED
                        };
                        icons::paint(
                            ui.painter(),
                            Rect::from_center_size(info_center, Vec2::splat(12.0)),
                            Icon::Info,
                            info_ink,
                        );
                    }
                    if !can {
                        continue;
                    }
                    self.reveal_if(selected, &body_resp);
                    let folder = grouped.then(|| category.clone());
                    list.push((Selection::Effect(e.match_name.clone()), folder));
                    if body_resp.clicked() || body_resp.drag_started() {
                        ui.memory_mut(|m| m.surrender_focus(search_id));
                    }
                    if body_resp.clicked() {
                        self.selection = Some(Selection::Effect(e.match_name.clone()));
                    }
                    crate::drag_feedback::source(
                        &body_resp,
                        || crate::drag_feedback::Ghost::of(&body_resp, 1),
                        || EffectDrag::Effect(e.match_name.clone()),
                    );
                    if bae_ui::clicks::double_clicked(&body_resp) {
                        apply = Some(e.match_name.clone());
                    }
                }
            }
            for found in tools.iter().flatten() {
                if !found.find.to_lowercase().contains(&query) {
                    continue;
                }
                // Two lines, neither wider than the panel.
                let line = vec2(ui.available_width(), ui.spacing().interact_size.y);
                let from_right = egui::Layout::right_to_left(egui::Align::Center);
                ui.allocate_ui_with_layout(line, from_right, |ui| {
                    ui.add_space(EDGE);
                    if widgets::link(ui, &found.button).clicked() {
                        tool = Some(found.does.clone());
                    }
                    let rest = egui::Layout::left_to_right(egui::Align::Center);
                    ui.with_layout(rest, |ui| {
                        ui.add_space(EDGE);
                        ui.add(egui::Label::new(&found.name).truncate());
                    });
                });
                ui.horizontal(|ui| {
                    ui.add_space(EDGE);
                    let place = egui::RichText::new(&found.place).weak();
                    ui.add(egui::Label::new(place).truncate());
                });
            }
            // Not here: perhaps there.
            #[cfg(feature = "upstream-market")]
            if searching {
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.add_space(EDGE);
                    market = widgets::link(ui, tr(MARKET)).clicked();
                });
            }
        });
        self.rows = list;
        #[cfg(feature = "upstream-market")]
        if market {
            open_market(cx, &self.search);
        }
        if let Some(Invocation { id, params }) = tool {
            cx.invoke_with(&id, params);
        }
        // Properties, items and effects dragged onto the list are saved in a
        // preset (AE: not on the search field).
        if ui.rect_contains_pointer(list_area)
            && let Some(parts) = crate::presets::save::dragged(ui.ctx())
        {
            crate::drag_feedback::accept(ui.ctx());
            if crate::drag_feedback::released(ui.ctx()) {
                egui::DragAndDrop::clear_payload(ui.ctx());
                let session = common::session(cx.resources);
                let what = crate::presets::save::dropped(cx.stage, &session, &parts);
                session.lock().preset_to_save = what;
                cx.invoke(actions::ids::SAVE_PRESET);
            }
        }
        // Double-click: onto the active composition's selected layers (one
        // undo step); without one, nothing happens (AE).
        if let Some(m) = apply {
            let layers = super::selected_layers(cx);
            super::apply(cx, &layers, &m);
        }
        if let Some((source, parts)) = apply_preset {
            let selected = super::selected_layers(cx);
            crate::presets::apply_to_selection(cx, &selected, &source, &parts);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Registered effects AE's directory does not have are listed, a
    /// plug-in's with no category too (under the plug-in's folder); AE's
    /// preset controls are not: they come with presets.
    #[test]
    fn uncategorized_plugin_effects_are_listed_but_not_preset_controls() {
        use bae_render::effect::registry_id;
        let mut app = bae_app::AppBuilder::new();
        app.add_module(bae_effects::EffectsModule);
        let defs = app.build().registry::<bae_model::EffectDef>();
        let owner = bae_app::Owner::plugin("vendor");
        for (m, plugin, category) in [
            ("Vendor Glow", true, ""),
            ("Vendor Edge", false, ""),
            ("Vendor Old", true, bae_model::effect::UNLISTED),
        ] {
            let def = bae_model::EffectDef {
                match_name: m.into(),
                name: m.into(),
                category: category.into(),
                plugin: plugin.then(|| bae_model::PluginRef {
                    id: "vendor".into(),
                    version: "1".into(),
                }),
                params: Vec::new(),
                thread_safe: true,
                gpu: false,
            };
            defs.register(owner.clone(), registry_id(m).into_owned(), def)
                .unwrap();
        }
        let rows = registry_rows(&defs);
        let listed = |m: &str| rows.iter().find(|r| r.match_name == m);
        assert_eq!(
            listed("Vendor Glow").map(|r| r.folder.as_str()),
            Some("vendor")
        );
        // The group they are in has a title.
        assert_eq!(
            listed("Vendor Glow").map(|r| r.category.as_str()),
            Some("Uncategorized")
        );
        assert!(listed("Vendor Edge").is_some());
        assert!(listed("Vendor Old").is_none());
        for m in [
            "ADBE CM Throw",
            "ADBE Sample Image",
            "ADBE Separate XYZ Position",
        ] {
            assert!(defs.contains(&registry_id(m)), "{m} is registered");
            assert!(listed(m).is_none(), "{m} is listed");
        }
    }

    /// Up / Down move through the rows as drawn (search results too), Left /
    /// Right close and open the selection's category.
    #[test]
    fn arrow_keys_move_the_selection() {
        let effect = |m: &str| {
            (
                Selection::Effect(m.into()),
                Some("Blur & Sharpen".to_owned()),
            )
        };
        let mut panel = EffectsPanel {
            rows: vec![
                (Selection::Builtin("Fade In"), None),
                effect("a"),
                effect("b"),
            ],
            ..Default::default()
        };
        panel.step = 1;
        panel.navigate();
        assert!(panel.selection == Some(Selection::Builtin("Fade In")) && panel.reveal);
        panel.step = 5;
        panel.navigate();
        assert!(panel.selection == Some(Selection::Effect("b".into())));
        panel.step = -1;
        panel.fold = 1;
        panel.navigate();
        assert!(panel.selection == Some(Selection::Effect("a".into())));
        assert!(panel.open.contains("Blur & Sharpen"));
        panel.fold = -1;
        panel.navigate();
        assert!(!panel.open.contains("Blur & Sharpen"));
    }
    #[test]
    fn depth_and_gpu_filters_combine_and_persist() {
        let options = Options {
            gpu_only: true,
            all_depths: false,
            ..Default::default()
        };
        let flags = |name| {
            super::super::directory()
                .iter()
                .find(|e| e.match_name == name)
                .unwrap()
                .capabilities
        };
        assert!(options.accepts(flags("ADBE Gaussian Blur 2"), 4));
        assert!(!options.accepts(flags("ADBE Gaussian Blur"), 4));
        assert!(!options.accepts(8 | 1, 4));
        let state = serde_json::to_value(options).unwrap();
        let restored = EffectsPanel::restore(Some(&state));
        assert_eq!(restored.save_state(), Some(state));
    }
}

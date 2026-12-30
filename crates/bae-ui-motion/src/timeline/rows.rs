//! Outline rows: layer switches, names and Parent & Link; property rows with
//! stopwatches, values and keyframes; expression rows.

use super::*;
use bae_anim::FrameBlending;
use switches::{Swept, SwitchValue};

/// Where names have to end: the values under them start with the switches.
fn values_x(cols: &Cols) -> f32 {
    cols.x(Column::Switches) - 4.0
}

/// A painter for what comes before the values in the row `rect`.
fn before_values(p: &egui::Painter, cols: &Cols, rect: Rect) -> egui::Painter {
    let mut column = rect;
    column.max.x = rect.left() + values_x(cols);
    widgets::in_column(p, column)
}

/// Horizontal step per nesting level in the timeline outline (AE 26).
const TREE_INDENT_STEP: f32 = 19.0;

/// Center x of the disclosure twirl for a child row at `depth`, anchored to the
/// layer's own twirl and clamped so it never collides with the values area.
fn tree_twirl_x(l: f32, cols: &Cols, depth: usize) -> f32 {
    let base = l + cols.right(Column::Av) + 7.0;
    let most = (l + values_x(cols) - 32.0).max(base);
    (base + depth as f32 * TREE_INDENT_STEP).min(most)
}

/// Formats a per-layer Render Time cell without rounding non-zero sub-10µs
/// durations to a misleading `0.00 ms`.
fn format_layer_render_time(d: std::time::Duration) -> String {
    let unit = tr("ms");
    if d.is_zero() {
        return format!("0.00 {unit}");
    }
    let ms = d.as_secs_f64() * 1000.0;
    if ms < 0.01 {
        format!("< 0.01 {unit}")
    } else {
        format!("{ms:.2} {unit}")
    }
}

/// Smooth AE 2026 Composition Profiler heat color: cool teal-cyan for fast
/// layers → soft green → warm olive yellow-green → ochre-gold → warm coral.
fn render_time_heat_color(t: f32) -> Color32 {
    const STOPS: [(f32, [u8; 3]); 5] = [
        (0.00, [0x4c, 0xc7, 0xa2]),
        (0.25, [0x7e, 0xcd, 0x80]),
        (0.50, [0xb5, 0xc5, 0x72]),
        (0.80, [0xc9, 0xad, 0x63]),
        (1.00, [0xd9, 0x82, 0x5b]),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            let lerp =
                |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * f).round() as u8;
            return Color32::from_rgb(lerp(c0[0], c1[0]), lerp(c0[1], c1[1]), lerp(c0[2], c1[2]));
        }
    }
    let last = STOPS[STOPS.len() - 1].1;
    Color32::from_rgb(last[0], last[1], last[2])
}

/// Computes the horizontal bar ratio (`0.0..=1.0`, relative to the slowest
/// layer in the composition) and AE 2026 heat color for a layer's Render Time
/// cell.
fn render_time_bar(
    elapsed: std::time::Duration,
    max_layer_time: std::time::Duration,
    frame_budget: std::time::Duration,
) -> Option<(f32, Color32)> {
    let max_s = max_layer_time.as_secs_f64();
    let elapsed_s = elapsed.as_secs_f64();
    if elapsed.is_zero() || max_s <= 0.0 {
        return None;
    }
    let ratio = (elapsed_s / max_s).clamp(0.0, 1.0) as f32;
    let budget_share = if frame_budget.is_zero() {
        0.0
    } else {
        (elapsed_s / frame_budget.as_secs_f64()) as f32
    };
    let heat = (ratio.powf(0.6) * 0.82).min(0.82) + (budget_share / 1.5).clamp(0.0, 1.0) * 0.18;
    Some((ratio, render_time_heat_color(heat)))
}

/// AE's name of a layer switch, for screen readers.
pub(super) fn switch_name(icon: Icon) -> &'static str {
    match icon {
        Icon::Eye => "Video",
        Icon::Speaker => "Audio",
        Icon::Solo => "Solo",
        Icon::Lock => "Lock",
        Icon::Shy => "Shy",
        Icon::Collapse => "Collapse Transformations",
        Icon::Quality => "Quality and Sampling",
        Icon::Fx => "Effects",
        Icon::FrameBlend => "Frame Blending",
        Icon::MotionBlur => "Motion Blur",
        Icon::Adjustment => "Adjustment Layer",
        Icon::Cube | Icon::AxisLocal => "3D Layer",
        _ => "Switch",
    }
}

/// A click on one of the layer's times. One of several selected layers answers for all
/// of them.
fn time_clicked(
    cx: &mut PanelContext<'_>,
    session: &SharedSession,
    info: &CompInfo,
    layer: &PrimPath,
    click: columns::TimeClick,
) {
    use crate::dialogs::{self, go_to_time::Of};
    let (now, frame) = (session.lock().time(&info.path), info.frame_duration());
    let stage = cx.stage;
    let column = match click {
        columns::TimeClick::ToNow(id) => {
            return actions::edge_to_time(cx, stage, layer, id, now, frame);
        }
        columns::TimeClick::Asks(column) => column,
    };
    let mut layers = vec![layer.clone()];
    let selected = session.lock().selected_layers.clone();
    if selected.contains(layer) {
        layers.extend(selected.iter().filter(|l| *l != layer).cloned());
    }
    let t = query::layer_timing(stage, layer);
    let (first, end) = (t.in_point.min(t.out_point), t.in_point.max(t.out_point));
    match column {
        Column::In => dialogs::layer_edge_time(cx, info, Of::In(layers), first),
        Column::Out => dialogs::layer_edge_time(cx, info, Of::Out(layers), end - frame),
        _ => dialogs::time_stretch(cx, session, &layers),
    }
}

impl TimelinePanel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn row_ui(
        &mut self,
        ui: &mut Ui,
        graph_ui: &Ui,
        cx: &mut PanelContext<'_>,
        session: &SharedSession,
        info: &CompInfo,
        cols: &Cols,
        axis: &TimeAxis,
        row: &Row,
        rect: Rect,
        last_visible: bool,
        switch_input: switches::SwitchInput,
        layers: &super::TimelineLayers,
        unavailable: &crate::footage_status::Items,
        parent_items: &[&str],
        max_layer_render_time: std::time::Duration,
        key_rects: &mut Vec<(Rect, KeyRef)>,
    ) {
        let stage = cx.stage;
        let now = session.lock().time(&info.path);
        let l = rect.left();
        let cy = rect.center().y;
        let layer = &layers.paths[row.layer_index];
        let layer_selected = session.lock().selected_layers.contains(layer);
        let outline = Rect::from_min_max(rect.min, pos2(axis.left, rect.bottom()));
        let graph = Rect::from_min_max(
            pos2(axis.left, rect.top()),
            pos2(rect.right(), rect.bottom()),
        );
        // An effect or preset dragged from Effects & Presets over a layer's
        // row (its columns or its bar): AE 26 lights the layer's name like a
        // selected one; a drop applies it.
        let fx_target = matches!(row.kind, RowKind::Layer)
            && egui::DragAndDrop::has_payload_of_type::<crate::effects::EffectDrag>(ui.ctx())
            && (ui.rect_contains_pointer(outline) || graph_ui.rect_contains_pointer(graph));
        if fx_target {
            crate::drag_feedback::accept(ui.ctx());
            if crate::drag_feedback::released(ui.ctx())
                && let Some(fx) =
                    egui::DragAndDrop::take_payload::<crate::effects::EffectDrag>(ui.ctx())
            {
                fx.apply(cx, std::slice::from_ref(layer));
            }
        }
        {
            let p = graph_ui.painter();
            let prop_selected = match &row.kind {
                RowKind::Prop { path, attr, .. } => session
                    .lock()
                    .selected_props
                    .iter()
                    .any(|(p, a)| p == path && a == attr),
                _ => false,
            };
            let bg = match &row.kind {
                RowKind::Layer if layer_selected => color::ROW_SELECTED,
                RowKind::Layer => color::ROW,
                RowKind::Prop { .. } if prop_selected => color::ROW_SELECTED,
                RowKind::Group { id, .. } if session.lock().selected_groups.contains(id) => {
                    color::ROW_SELECTED
                }
                _ => color::PANEL,
            };
            p.rect_filled(outline, 0.0, bg);
            // AE: the time graph is #262626 for layers and properties; a
            // selected layer's row is highlighted across it.
            p.rect_filled(
                graph,
                0.0,
                if matches!(row.kind, RowKind::Layer) && layer_selected {
                    color::ROW_SELECTED
                } else {
                    color::TIMELINE_BG
                },
            );
            if !matches!(row.kind, RowKind::Waveform { line } if line + 1 < WAVEFORM_ROWS) {
                p.hline(
                    rect.x_range(),
                    rect.bottom() - 0.5,
                    Stroke::new(1.0, color::SEPARATOR),
                );
            }
        }
        let base = ui.id().with((layer.as_str(), row.depth, row_key(row)));
        let rid = |s: &str| base.with(s);
        // Screen readers tell the rows' controls apart by layer (issue #128).
        let layer_ctx = bae_ui::a11y::layer(
            Some(row.layer_index + 1),
            &query::display_name_of(stage, layer),
        );

        match &row.kind {
            RowKind::Layer => {
                // A/V switches.
                let av = |i: usize| {
                    Rect::from_min_size(
                        pos2(l + cols.x(Column::Av) + SW * i as f32, rect.top()),
                        vec2(SW, ROW_H),
                    )
                };
                let locked = query::is_locked(stage, layer);
                for (i, attr, icon) in [
                    (0, "enabled", Icon::Eye),
                    (1, "audio_enabled", Icon::Speaker),
                    (2, "solo", Icon::Solo),
                    (3, "locked", Icon::Lock),
                ] {
                    if !cols.visible(Column::Av) {
                        break;
                    }
                    if !self.around.has_switch(stage, layer, attr) {
                        continue;
                    }
                    let on = bool_attr(stage, layer, attr);
                    let hidden = attr == "enabled" && self.around.hides(stage, layer);
                    self.switch_cell(
                        ui,
                        switch_input,
                        cx,
                        av(i),
                        rid(attr),
                        layer,
                        &layer_ctx,
                        attr,
                        icon,
                        on.into(),
                        locked,
                        hidden,
                    );
                }
                let p = ui.painter();
                if cols.visible(Column::Label) {
                    // AE 26: a 13 pt swatch centered in the 20 pt row.
                    icons::swatch(
                        p,
                        pos2(l + cols.x(Column::Label) + 10.0, cy),
                        13.0,
                        theme::label_color(label_of(stage, layer)),
                    );
                }
                if cols.visible(Column::Index) {
                    let index = row.layer_index + 1;
                    p.text(
                        pos2(l + cols.x(Column::Index) + 8.0, cy),
                        Align2::LEFT_CENTER,
                        index.to_string(),
                        theme::small(),
                        color::TEXT,
                    );
                }
                // AE: a click on the swatch, with either button, opens Edit ▸
                // Label (Select Label Group, the colors) for the layer.
                if cols.visible(Column::Label) {
                    let mut swatch = ui
                        .interact(
                            // (All of its column: beside it is an empty place.)
                            cols.cell(Column::Label, rect),
                            rid("label"),
                            Sense::click(),
                        )
                        .labeled(
                            egui::WidgetType::Button,
                            &bae_ui::a11y::context(&[&layer_ctx, tr("Label")]),
                        );
                    if swatch.secondary_clicked() {
                        swatch.flags |= egui::response::Flags::FAKE_PRIMARY_CLICKED;
                    }
                    if swatch.clicked() && !session.lock().selected_layers.contains(layer) {
                        select_layer(session, stage, layer, egui::Modifiers::NONE);
                    }
                    #[cfg(test)]
                    self.last_label.push((layer.clone(), swatch.rect));
                    common::popup_menu(&swatch, &mut |ui| {
                        if let Some(crate::catalog::Node::Submenu(sub)) =
                            menus::catalog_entry("Edit", "Label")
                        {
                            menus::catalog_nodes(ui, cx, sub.children);
                        }
                    });
                }
                // Twirl.
                let tw = Rect::from_center_size(
                    pos2(l + cols.right(Column::Av) + 7.0, cy),
                    vec2(12.0, 12.0),
                );
                let folded = self.is_folded(layer, &session.lock());
                // U on a layer without keyframes: closed (AE).
                let empty = self.shows_nothing(layer);
                let open = !folded
                    && !empty
                    && (self.expanded.contains(layer.as_str())
                        || session.lock().reveal.contains_key(layer));
                icons::paint(
                    ui.painter(),
                    tw,
                    if open {
                        Icon::ChevronDown
                    } else {
                        Icon::ChevronRight
                    },
                    color::ICON,
                );
                // (Its whole cell: beside it is an empty place.)
                let cell = Rect::from_min_size(
                    pos2(l + cols.right(Column::Av), rect.top()),
                    vec2(15.0, ROW_H),
                );
                if ui
                    .interact(cell, rid("twirl"), Sense::click())
                    .labeled_toggle(
                        egui::WidgetType::CollapsingHeader,
                        &bae_ui::a11y::context(&[
                            &layer_ctx,
                            tr(if open { "Collapse" } else { "Expand" }),
                        ]),
                        open,
                    )
                    .clicked()
                {
                    session.lock().hidden_rows.remove(layer);
                    // A folded layer opens showing all its properties.
                    if folded || empty {
                        session.lock().reveal.remove(layer);
                        self.folded.remove(layer);
                        self.expanded.insert(layer.to_string());
                    } else if ui.input(|i| i.modifiers.command) {
                        // AE: Cmd/Ctrl-click twirls the layer and all of it.
                        session.lock().reveal.remove(layer);
                        self.toggle_all(stage, layer, layer.as_str());
                    } else if session.lock().reveal.remove(layer).is_some() {
                        self.expanded.remove(layer.as_str());
                    } else {
                        self.toggle(layer.as_str());
                    }
                }
                // AE 26: the layer's type before its name (T, a star, the
                // solid's color …).
                let icon_c = pos2(l + cols.x(Column::Name) + 9.0, cy);
                let missing = stage
                    .prim(layer)
                    .and_then(|p| {
                        p.value("source")
                            .and_then(bae_model::Value::as_prim_ref)
                            .cloned()
                    })
                    .is_some_and(|source| unavailable.contains_key(&source));
                paint_layer_type(ui.painter(), stage, layer, icon_c, missing);
                // AE: a guide layer's mark comes after the type, and the name
                // moves over for it.
                let guide = bool_attr(stage, layer, "guide");
                if guide {
                    let mark = Rect::from_center_size(
                        pos2(icon_c.x + GUIDE_MARK_W + 1.0, cy),
                        vec2(GUIDE_MARK_W, ROW_H),
                    );
                    paint_guide_mark(ui.painter(), mark.center());
                    let tip = tr("Guide Layer");
                    ui.interact(mark, rid("guide"), Sense::hover())
                        .on_hover_text(tip)
                        .labeled(
                            egui::WidgetType::Image,
                            &bae_ui::a11y::context(&[&layer_ctx, tip]),
                        );
                }
                let name_left = if guide { 19.0 + GUIDE_MARK_W } else { 19.0 };
                // Double-click opens a precomp or renames an ordinary layer.
                let name_rect = Rect::from_min_max(
                    pos2(l + cols.x(Column::Name) + name_left, rect.top()),
                    pos2(l + cols.right(Column::Name) - 2.0, rect.bottom()),
                );
                let name = query::display_name_of(stage, layer);
                let source_name = stage
                    .prim(layer)
                    .and_then(|p| p.value("source").and_then(bae_model::Value::as_prim_ref))
                    .map(|p| query::display_name_of(stage, p));
                let display_name = match source_name {
                    Some(source) if !self.columns.layer_names => source,
                    Some(source) if source == name => format!("[{source}]"),
                    _ => name.clone(),
                };
                if self.rename.as_ref().is_some_and(|(p, _)| p == layer) {
                    let mut done = None;
                    if let Some((_, buf)) = &mut self.rename {
                        done = common::rename_field(ui, name_rect, buf, rid("rename"));
                    }
                    if let Some(result) = done {
                        if let Some(new) = result.filter(|n| !n.trim().is_empty() && *n != name) {
                            self.columns.layer_names = true;
                            cx.invoke_with("layer.set_name", json!({"layer": layer, "name": new}));
                        }
                        self.rename = None;
                    }
                } else {
                    // A selected layer's name sits on a light field (AE 26),
                    // as does a drop target's.
                    let ink = if layer_selected || fx_target {
                        ui.painter().rect_filled(
                            Rect::from_min_max(
                                pos2(name_rect.left(), rect.top()),
                                pos2(name_rect.right(), rect.bottom() - 1.0),
                            ),
                            0.0,
                            color::NAME_FIELD,
                        );
                        color::NAME_TEXT
                    } else {
                        color::TEXT_STRONG
                    };
                    // Others changing its properties now: their marks at
                    // the end of the name.
                    let editors = crate::presence::changing_in(cx.resources, layer);
                    widgets::clipped_text(
                        ui.painter(),
                        pos2(name_rect.left() + 5.0, cy),
                        &display_name,
                        theme::body(),
                        ink,
                        name_rect.width()
                            - 3.0
                            - editors.len() as f32 * crate::presence::EDITING_MARK_STEP,
                    );
                    let resp = ui
                        // (With the type's icon, as in AE.)
                        .interact(
                            name_rect.with_min_x(l + cols.x(Column::Name) + 2.0),
                            rid("name"),
                            Sense::click_and_drag(),
                        )
                        // "Layer 2 “Solid 1”": two layers may share a name (#128).
                        .labeled_toggle(
                            egui::WidgetType::SelectableLabel,
                            &layer_ctx,
                            layer_selected,
                        );
                    crate::presence::editing_marks(
                        ui,
                        pos2(name_rect.right() - 6.0, cy),
                        -crate::presence::EDITING_MARK_STEP,
                        rid("editing"),
                        &editors,
                    );
                    if resp.clicked() {
                        select_layer(session, stage, layer, ui.input(|i| i.modifiers));
                    }
                    if bae_ui::clicks::double_clicked(&resp) {
                        crate::layer_panel::open_clicked(
                            cx,
                            session,
                            layer,
                            ui.input(|i| i.modifiers.alt),
                            crate::tools::shared(cx.resources).current(),
                        );
                    }
                    if resp.drag_started_by(egui::PointerButton::Primary) && !locked {
                        if !layer_selected {
                            select_layer(session, stage, layer, egui::Modifiers::NONE);
                        }
                        self.drag = Some(Drag::Reorder {
                            layers: session.lock().selected_layers.clone(),
                        });
                    }
                    let mut menu_out = None;
                    crate::common::context_menu(&resp, &mut |ui| {
                        if !session.lock().selected_layers.contains(layer) {
                            select_layer(session, stage, layer, egui::Modifiers::NONE);
                        }
                        menu_out = menus::layer_menu(ui, cx, session, layer);
                    });
                    if menu_out == Some(menus::LayerMenuOut::Rename) {
                        self.rename = Some((layer.clone(), name.clone()));
                    }
                }
                if cols.visible(Column::Switches) {
                    // Switches (AE: their boxes sit 2 pt further right than the
                    // A/V ones, centered under the header icons).
                    let sw = |i: usize| {
                        Rect::from_min_size(
                            pos2(
                                l + cols.x(Column::Switches) + 2.0 + SW * i as f32,
                                rect.top(),
                            ),
                            vec2(SW, ROW_H),
                        )
                    };
                    let mut cell = |rect: Rect, attr, icon, on| {
                        self.switch_cell(
                            ui,
                            switch_input,
                            cx,
                            rect,
                            rid(attr),
                            layer,
                            &layer_ctx,
                            attr,
                            icon,
                            on,
                            locked,
                            false,
                        )
                    };
                    let kind = query::layer_kind(stage, layer);
                    // AE: a 3D layer without pixels of its own (a null) shows the
                    // axis icon instead of the cube.
                    let three_d = if kind.as_deref() == Some("null") {
                        Icon::AxisLocal
                    } else {
                        Icon::Cube
                    };
                    for (i, attr, icon) in [
                        (0, "shy", Icon::Shy),
                        (1, "collapse_transformation", Icon::Collapse),
                        (5, "motion_blur", Icon::MotionBlur),
                        (6, "adjustment_layer", Icon::Adjustment),
                        (7, "three_d", three_d),
                    ] {
                        if !switches::has_switch(stage, layer, attr) {
                            continue;
                        }
                        if switches::fixed_switch(kind.as_deref(), attr) {
                            let r = sw(i);
                            ui.interact(r, rid(attr), Sense::hover()).labeled(
                                egui::WidgetType::Label,
                                &bae_ui::a11y::context(&[&layer_ctx, tr(switch_name(icon))]),
                            );
                            let cell = switches::cell(r);
                            switches::paint_cell(ui.painter(), cell, false);
                            icons::paint(
                                ui.painter(),
                                Rect::from_center_size(cell.center(), vec2(15.0, 15.0)),
                                icon,
                                switches::FIXED_INK,
                            );
                            continue;
                        }
                        cell(sw(i), attr, icon, bool_attr(stage, layer, attr).into());
                    }
                    // Cameras and lights are always 3D: a fixed axis icon, no switch.
                    if switches::is_camera_or_light(kind.as_deref()) {
                        let r = sw(7);
                        ui.interact(r, rid("three_d"), Sense::hover()).labeled(
                            egui::WidgetType::Label,
                            &bae_ui::a11y::context(&[&layer_ctx, tr("3D Layer")]),
                        );
                        let cell = switches::cell(r);
                        switches::paint_cell(ui.painter(), cell, true);
                        icons::paint(
                            ui.painter(),
                            Rect::from_center_size(cell.center(), vec2(12.0, 12.0)),
                            Icon::AxisLocal,
                            color::ICON,
                        );
                    }
                    if let Some(mode) = frame_blending_switch(stage, layer) {
                        cell(
                            sw(4),
                            "frame_blending",
                            Icon::FrameBlend,
                            SwitchValue::Frames(mode),
                        );
                    }
                    // Effect switch (fx): only on layers with effects, like AE.
                    if !bae_motion::effect::effects_of(stage, layer).is_empty() {
                        let on = stage
                            .prim(layer)
                            .and_then(|v| query::static_value(&v, "effects_enabled"))
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true);
                        cell(sw(3), "effects_enabled", Icon::Fx, on.into());
                    }
                    if switches::has_switch(stage, layer, "quality") {
                        let quality = switches::quality_of(stage, layer);
                        cell(sw(2), "quality", Icon::Quality, quality);
                    }
                }
                // Modes: Mode, T, Track Matte (empty for cameras and lights, as in AE).
                if cols.visible(Column::Modes) && switches::has_switch(stage, layer, "blend_mode") {
                    self.modes_cells(
                        ui,
                        cx,
                        session,
                        cols,
                        rect,
                        layer,
                        &layers.paths,
                        layer_selected,
                        &layer_ctx,
                        base,
                    );
                }
                if cols.visible(Column::Parent) {
                    // Parent & Link: pick whip (left-aligned with the column title, as in
                    // AE) and dropdown.
                    let whip = Rect::from_min_size(
                        pos2(l + cols.x(Column::Parent) + PARENT_PAD, cy - 7.0),
                        vec2(14.0, 14.0),
                    );
                    icons::paint(ui.painter(), whip, Icon::Pickwhip, color::ICON);
                    let wresp = ui
                        .interact(
                            Rect::from_min_max(
                                pos2(whip.left() - 2.0, rect.top()),
                                pos2(whip.right() + 4.0, rect.bottom()),
                            ),
                            rid("whip"),
                            Sense::click_and_drag(),
                        )
                        .labeled(
                            egui::WidgetType::Button,
                            &bae_ui::a11y::context(&[&layer_ctx, tr("Parent Pick Whip")]),
                        );
                    // Cmd/Ctrl-click: remove the parent (Alt too: the layer jumps).
                    if wresp.clicked() && ui.input(|i| i.modifiers.command) {
                        let layers = if layer_selected {
                            session.lock().selected_layers.clone()
                        } else {
                            vec![layer.clone()]
                        };
                        let mods = ui.input(|i| i.modifiers);
                        cx.invoke_with("layer.set_parent", parent_params(&layers, None, now, mods));
                    }
                    if wresp.drag_started_by(egui::PointerButton::Primary) {
                        let layers = if layer_selected {
                            session.lock().selected_layers.clone()
                        } else {
                            vec![layer.clone()]
                        };
                        self.drag = Some(Drag::PickWhip {
                            layers,
                            origin: whip.center(),
                        });
                    }
                    let mut sel = layers.parent_numbers[row.layer_index];
                    let before = sel;
                    let drop_rect = Rect::from_min_max(
                        pos2(whip.right() + 4.0, rect.top() + 1.0),
                        pos2(l + cols.right(Column::Parent) - 4.0, rect.bottom() - 1.0),
                    );
                    let mut child = ui.new_child(
                        egui::UiBuilder::new()
                            .max_rect(drop_rect)
                            .id_salt(rid("parent")),
                    );
                    let current = parent_items[sel];
                    let dresp = widgets::dropdown(
                        &mut child,
                        rid("parent_dd"),
                        &mut sel,
                        parent_items,
                        drop_rect.width(),
                    )
                    .labeled_value(
                        egui::WidgetType::ComboBox,
                        &bae_ui::a11y::context(&[&layer_ctx, tr("Parent & Link")]),
                        current,
                    );
                    // AE: a right-click pops the same list.
                    if !locked {
                        let mut picked = None;
                        crate::common::context_menu(&dresp, &mut |ui| {
                            picked =
                                menus::parent_menu(ui, parent_items, before, row.layer_index + 1);
                        });
                        sel = picked.unwrap_or(sel);
                    }
                    if sel != before {
                        let parent = (sel > 0).then(|| layers.paths[sel - 1].clone());
                        if parent.as_ref() != Some(layer) {
                            let mods = ui.input(|i| i.modifiers);
                            cx.invoke_with(
                                "layer.set_parent",
                                parent_params(
                                    std::slice::from_ref(layer),
                                    parent.as_ref(),
                                    now,
                                    mods,
                                ),
                            );
                        }
                    }
                }
                if cols.visible(Column::Comment) {
                    let r = Rect::from_min_max(
                        pos2(l + cols.x(Column::Comment) + 2.0, rect.top()),
                        pos2(l + cols.right(Column::Comment) - 2.0, rect.bottom()),
                    );
                    let comment = stage
                        .prim(layer)
                        .and_then(|p| {
                            p.value("comment")
                                .and_then(|v| v.as_str())
                                .map(str::to_owned)
                        })
                        .unwrap_or_default();
                    if let Some((path, buffer)) = &mut self.comment_edit
                        && path == layer
                    {
                        if let Some(result) =
                            common::rename_field(ui, r, buffer, rid("edit_comment"))
                        {
                            if let Some(text) = result
                                && text != comment
                            {
                                cx.invoke_with("attr.set",json!({"path":layer,"attr":"comment","value":{"type":"string","value":text}}));
                            }
                            self.comment_edit = None;
                        }
                    } else {
                        widgets::clipped_text(
                            ui.painter(),
                            r.left_center(),
                            &comment,
                            theme::small(),
                            color::TEXT,
                            r.width(),
                        );
                        let resp = ui
                            .interact(r, rid("comment"), Sense::click())
                            .labeled_value(egui::WidgetType::Label, tr("Comment"), &comment);
                        if bae_ui::clicks::double_clicked(&resp) && !query::is_locked(stage, layer)
                        {
                            self.comment_edit = Some((layer.clone(), comment));
                        }
                    }
                }
                if cols.on_screen(Column::RenderTime) {
                    let (elapsed, breakdown, frame_total) = {
                        let s = session.lock();
                        (
                            s.layer_times.get(layer).copied(),
                            s.layer_timing_breakdowns.get(layer).copied(),
                            s.frame_render_time,
                        )
                    };
                    let text = elapsed.map_or_else(|| "—".into(), format_layer_render_time);
                    let cell = cols.cell(Column::RenderTime, rect);
                    let rt_resp = if elapsed.is_some() {
                        let r = ui
                            .interact(cell, rid("render_time"), Sense::click())
                            .labeled_value(egui::WidgetType::Button, tr("Render Time"), &text)
                            .on_hover_cursor(CursorIcon::PointingHand);
                        if r.hovered() {
                            ui.painter().rect_filled(cell.shrink(1.0), 3.0, color::ROW);
                        }
                        Some(r)
                    } else {
                        ui.interact(cell, rid("render_time_empty"), Sense::hover())
                            .on_hover_text(tr(
                                "Not rendered on this frame (hidden, audio-only, out of range, or < 0.01 ms eval).",
                            ));
                        None
                    };
                    let hovered = rt_resp.as_ref().is_some_and(egui::Response::hovered);
                    let bar_info = elapsed.and_then(|e| {
                        let frame_budget = std::time::Duration::from_secs_f64(
                            1.0 / info.frame_rate.as_f64().max(1.0),
                        );
                        render_time_bar(e, max_layer_render_time, frame_budget)
                    });
                    // AE 2026 layout: right-aligned colored render time on the
                    // left, solid rounded horizontal bar on the right.
                    let show_bar = cell.width() >= 68.0;
                    let text_right = if show_bar {
                        let text_w = (cell.width() * 0.46).clamp(44.0, 56.0);
                        cell.left() + 4.0 + text_w
                    } else {
                        cell.right() - 4.0
                    };
                    let text_color = if hovered {
                        color::TEXT_STRONG
                    } else if let Some((_, heat)) = bar_info {
                        heat
                    } else if elapsed.is_some() {
                        color::TEXT
                    } else {
                        color::TEXT_DIM
                    };
                    let text_clip = Rect::from_min_max(
                        pos2(cell.left() + 2.0, cell.top()),
                        pos2(text_right, cell.bottom()),
                    );
                    ui.painter().with_clip_rect(text_clip).text(
                        pos2(text_right, cy),
                        Align2::RIGHT_CENTER,
                        &text,
                        theme::small(),
                        text_color,
                    );
                    if show_bar && let Some((ratio, heat)) = bar_info {
                        let bar_left = text_right + 6.0;
                        let bar_max_w = (cell.right() - 6.0 - bar_left).max(0.0);
                        let bar_h = (cell.height() - 6.0).max(4.0);
                        if bar_max_w >= 2.0 {
                            let bar_w = (bar_max_w * ratio).max(1.5).min(bar_max_w);
                            let bar = Rect::from_min_size(
                                pos2(bar_left, cy - bar_h * 0.5),
                                vec2(bar_w, bar_h),
                            );
                            ui.painter().rect_filled(bar, 1.5, heat);
                        }
                    }
                    if let (Some(elapsed), Some(resp)) = (elapsed, rt_resp.as_ref()) {
                        let layer_name = query::display_name_of(stage, layer);
                        timing_popover::show_layer_breakdown(
                            ui,
                            resp,
                            layer,
                            &layer_name,
                            frame_total,
                            elapsed,
                            breakdown,
                        );
                    }
                }
                #[cfg(test)]
                self.last_in_out.push((
                    layer.clone(),
                    cols.cell(Column::In, rect),
                    cols.cell(Column::Out, rect),
                ));
                if let Some(click) = cols.extra_cells(ui, stage, info, layer, rect)
                    && !query::is_locked(stage, layer)
                {
                    time_clicked(cx, session, info, layer, click);
                }
                // Duration bar.
                if !self.graph_mode {
                    self.layer_bar(
                        graph_ui,
                        cx,
                        session,
                        info,
                        axis,
                        layer,
                        &layer_ctx,
                        rect,
                        layer_selected,
                    );
                    self.layer_markers_ui(graph_ui, cx, session, info, axis, layer, rect);
                }
            }
            RowKind::Waveform { line } => {
                if line + 1 < WAVEFORM_ROWS && !last_visible {
                    return;
                }
                let top = rect.top() - *line as f32 * ROW_H;
                let area = Rect::from_min_size(
                    pos2(graph.left(), top),
                    vec2(graph.width(), WAVEFORM_ROWS as f32 * ROW_H),
                );
                let label_x = tree_twirl_x(l, cols, row.depth) + 15.0;
                widgets::clipped_text(
                    ui.painter(),
                    pos2(label_x, area.center().y),
                    tr("Waveform"),
                    theme::body(),
                    color::TEXT,
                    (l + cols.x(Column::Switches) - label_x - 4.0).max(0.0),
                );
                // (On the time graph's side: what `ui` paints ends before it.)
                self.waveforms.draw(
                    graph_ui,
                    stage,
                    layer,
                    axis,
                    area,
                    waveform::tint(stage, layer),
                    self.display.rectified,
                );
            }
            RowKind::Group { id, label, open } => {
                let mask = crate::session::group_prim(id)
                    .filter(|p| p.parent() == layer.child("masks").ok());
                let mask_locked = mask
                    .as_ref()
                    .is_some_and(|m| crate::masks::locked(stage, m));
                if let Some(prim) = crate::session::group_prim(id)
                    && stroke_row::has_eye(stage, &prim)
                {
                    let title = bae_ui::a11y::context(&[&layer_ctx, tr(label)]);
                    self.eye(ui, cx, cols, rect, base, &title, &prim);
                }
                // A paint stroke's eye, blend mode and duration bar (AE).
                let stroke = crate::session::group_prim(id).filter(|p| {
                    let view = stage.prim(p);
                    view.is_some_and(|v| v.is_a(&bae_model::PrimType::PAINT_STROKE))
                });
                if let Some(stroke) = &stroke {
                    let title = bae_ui::a11y::context(&[&layer_ctx, label]);
                    let lit = session.lock().selected_groups.contains(id);
                    self.stroke_switches(ui, cx, cols, rect, base, &title, stroke);
                    if !self.graph_mode {
                        self.stroke_bar(graph_ui, cx, info, axis, rect, &title, stroke, lit);
                    }
                }
                // AE: a closed group shows where the keyframes inside it are.
                if !*open && !self.graph_mode {
                    let times = self.closed_group_keys(stage, layer, id);
                    let graph = Rect::from_min_max(pos2(axis.left, rect.top()), rect.max);
                    let p = graph_ui.painter().with_clip_rect(graph);
                    let mut drawn = None;
                    for t in times.iter() {
                        let x = axis.x(*t);
                        if graph.x_range().expand(3.0).contains(x) && keys::apart(&mut drawn, x) {
                            p.circle_filled(pos2(x, cy), 2.5, color::TEXT_DIM);
                        }
                    }
                    #[cfg(test)]
                    self.last_summary.push((id.clone(), times.to_vec()));
                }
                let twirl_x = tree_twirl_x(l, cols, row.depth);
                let mut label_x = twirl_x + 15.0;
                let tw = Rect::from_center_size(pos2(twirl_x, cy), vec2(12.0, 12.0));
                icons::paint(
                    &before_values(ui.painter(), cols, rect),
                    tw,
                    if *open {
                        Icon::ChevronDown
                    } else {
                        Icon::ChevronRight
                    },
                    color::ICON,
                );
                if let Some(mask) = &mask {
                    let row = mask_row::MaskRow {
                        mask,
                        layer,
                        title: &bae_ui::a11y::context(&[&layer_ctx, tr(label)]),
                        rect,
                        color_x: twirl_x + 9.0,
                        base,
                    };
                    self.mask_controls(ui, cx, session, cols, &row, now);
                    label_x += mask_row::COLOR_W;
                }
                // AE: only the arrow expands; the name selects the row (Shift or
                // Cmd/Ctrl adds), for Copy, Paste, Duplicate and Delete.
                let twirl = ui
                    .interact(tw.expand(3.0), rid("group"), Sense::click())
                    .labeled_toggle(
                        egui::WidgetType::CollapsingHeader,
                        &bae_ui::a11y::context(&[&layer_ctx, tr(label)]),
                        *open,
                    );
                if twirl.clicked() {
                    let reveal = self.opened_by(layer, id, &session.lock());
                    if let Some(reveal) = reveal {
                        if *open {
                            self.closed.insert(id.clone(), reveal);
                        } else {
                            self.closed.remove(id);
                            let mut s = session.lock();
                            let inner = crate::reveal::open_group(stage, &mut s, layer, id);
                            let inner = inner.into_iter().map(|id| (id, reveal.clone()));
                            self.closed.extend(inner);
                        }
                    // AE: Cmd/Ctrl-click twirls the group and all inside it.
                    } else if ui.input(|i| i.modifiers.command) {
                        self.toggle_all(stage, layer, id);
                    } else {
                        self.toggle(id);
                    }
                }
                let selected = session.lock().selected_groups.contains(id);
                let effect = crate::session::group_prim(id)
                    .filter(|p| bae_motion::effect::layer_of_effect(p).is_some());
                let name_left = if mask.is_some() {
                    label_x - 2.0
                } else {
                    twirl_x + 8.0
                };
                let name = ui
                    .interact(
                        Rect::from_min_max(
                            pos2(name_left, rect.top()),
                            pos2(
                                (l + cols.x(Column::Switches)).max(name_left + 4.0),
                                rect.bottom(),
                            ),
                        ),
                        rid("group_name"),
                        // Effect rows drag (reorder, copy onto another layer);
                        // any item to Effects & Presets, to be saved there.
                        Sense::click_and_drag(),
                    )
                    .labeled_toggle(
                        egui::WidgetType::SelectableLabel,
                        &bae_ui::a11y::context(&[&layer_ctx, tr(label), tr("Select")]),
                        selected,
                    );
                #[cfg(test)]
                self.last_groups
                    .push((id.clone(), tw.center(), pos2(label_x + 16.0, cy)));
                if let Some(effect) = &effect {
                    let drag = crate::effects::EffectDrag::existing(stage, session, effect);
                    let count = match &drag {
                        crate::effects::EffectDrag::Existing(e) => e.len(),
                        _ => 1,
                    };
                    crate::drag_feedback::source(
                        &name,
                        || crate::drag_feedback::Ghost::of(&name, count),
                        || drag,
                    );
                    // Effects of this layer dropped on an effect row go above it.
                    if let Some(dragged) = name.dnd_hover_payload::<crate::effects::EffectDrag>()
                        && let Some(moved) = dragged.moved_within(layer)
                        && !moved.contains(effect)
                    {
                        crate::drag_feedback::accept(ui.ctx());
                        ui.painter().hline(
                            name.rect.x_range(),
                            rect.top(),
                            egui::Stroke::new(2.0, color::ACCENT),
                        );
                        if name
                            .dnd_release_payload::<crate::effects::EffectDrag>()
                            .is_some()
                        {
                            let index =
                                crate::effects::reorder_index(stage, layer, moved, Some(effect));
                            cx.invoke_with(
                                "effect.reorder",
                                json!({"effects": moved, "index": index}),
                            );
                        }
                    }
                }
                // A mask, a shape, a text animator; Transform, Effects and the
                // like stay (AE).
                if effect.is_none() && crate::session::group_prim(id).is_some() {
                    crate::drag_feedback::source(
                        &name,
                        || crate::drag_feedback::Ghost::of(&name, 1),
                        || crate::presets::save::Part::Group(id.clone()),
                    );
                }
                if name.clicked() && ui.input(|i| i.modifiers.alt && i.modifiers.shift) {
                    // AE: Alt/Opt+Shift-click hides the group from the outline.
                    session
                        .lock()
                        .hidden_rows
                        .entry(layer.clone())
                        .or_default()
                        .insert(id.clone());
                } else if name.clicked()
                    && query::locked_layer_of(stage, layer).is_none()
                    && let Some(effect) = &effect
                {
                    // Effect rows select like Effect Controls (one selection).
                    let mods = ui.input(|i| i.modifiers);
                    session.lock().click_effect(stage, effect, mods);
                } else if name.clicked()
                    && query::locked_layer_of(stage, layer).is_none()
                    && id.ends_with("#effects")
                {
                    // The Effects group: all of its effects (Copy, Delete …
                    // act on them, not on the layer), the group row lit.
                    let mut s = session.lock();
                    s.select_effects(bae_motion::effect::effects_of(stage, layer));
                    s.selected_groups.push(id.clone());
                } else if name.clicked()
                    && query::locked_layer_of(stage, layer).is_none()
                    && !mask_locked
                {
                    let mods = ui.input(|i| i.modifiers);
                    let mut s = session.lock();
                    // AE: Shift-click selects the masks (or shape items) from
                    // the last one clicked to this one; Cmd/Ctrl toggles.
                    let range = mods
                        .shift
                        .then(|| group_range(stage, layer, s.group_anchor.as_deref()?, id))
                        .flatten();
                    if let Some(range) = range {
                        s.selected_groups = range;
                    } else if mods.shift || mods.command {
                        if let Some(i) = s.selected_groups.iter().position(|g| g == id) {
                            s.selected_groups.remove(i);
                        } else {
                            s.selected_groups.push(id.clone());
                        }
                        s.group_anchor = Some(id.clone());
                    } else {
                        s.selected_groups = vec![id.clone()];
                        s.selected_props.clear();
                        s.selected_keys.clear();
                        s.group_anchor = Some(id.clone());
                    }
                    s.selected_layers = vec![layer.clone()];
                    s.sync_effects_from_groups();
                }
                // Right-click: AE selects the row; a mask gets the
                // composition menu (Rename renames the mask), shape contents
                // Layer ▸ Mask and Shape Path (AE 26.2).
                let item = crate::session::group_prim(id).filter(|p| stage.has_prim(p));
                let is = |t: &bae_model::PrimType| {
                    item.as_ref()
                        .and_then(|p| stage.prim(p))
                        .is_some_and(|v| v.is_a(t))
                };
                let mask = is(&bae_model::PrimType::MASK);
                let shape_item = item.as_ref().is_some_and(|p| {
                    p.as_str()
                        .starts_with(&format!("{layer}/{}/", query::CONTENTS))
                });
                if name.secondary_clicked() && (mask || shape_item) && !selected {
                    let mut s = session.lock();
                    s.selected_groups = vec![id.clone()];
                    s.selected_layers = vec![layer.clone()];
                    s.selected_props.clear();
                    s.selected_keys.clear();
                }
                if query::locked_layer_of(stage, layer).is_none() && !mask_locked {
                    if mask {
                        let mut chosen = None;
                        crate::common::context_menu(&name, &mut |ui| {
                            chosen = crate::context_menu::show(
                                ui,
                                cx,
                                crate::context_menu::TIMELINE_BLANK,
                            );
                        });
                        if chosen == Some("Rename")
                            && let Some(p) = &item
                        {
                            self.rename_group =
                                Some((id.clone(), query::display_name_of(stage, p)));
                        }
                    } else if shape_item {
                        crate::common::context_menu(&name, &mut |ui| {
                            menus::shape_content_menu(ui, cx);
                        });
                    }
                }
                if self.rename_group.as_ref().is_some_and(|(g, _)| g == id) {
                    let field = Rect::from_min_max(
                        pos2(name_left, rect.top() + 1.0),
                        pos2(
                            (l + cols.x(Column::Switches) - 2.0).max(name_left + 14.0),
                            rect.bottom() - 1.0,
                        ),
                    );
                    let mut done = None;
                    if let Some((_, buf)) = &mut self.rename_group {
                        done = common::rename_field(ui, field, buf, rid("rename_group"));
                    }
                    if let Some(result) = done {
                        if let Some(prim) = crate::session::group_prim(id)
                            && let Some(new) = result.filter(|n| !n.trim().is_empty() && n != label)
                        {
                            cx.invoke_with(
                                "attr.set",
                                json!({"path": prim, "attr": "name", "value": {"type": "string", "value": new}}),
                            );
                        }
                        self.rename_group = None;
                    }
                } else {
                    let at = pos2(label_x, cy);
                    let room = l + values_x(cols) - at.x;
                    let (font, ink) = (theme::body(), color::TEXT);
                    let p = before_values(ui.painter(), cols, rect);
                    widgets::clipped_name(&p, at, label, font, ink, room);
                }
                // A stroke's Dashes: + and − (AE).
                if let Some(stroke) = id
                    .strip_suffix("#dashes")
                    .and_then(crate::session::group_prim)
                    && !query::is_locked(stage, layer)
                {
                    let has = bae_motion::shape_dash::dashes(stage, &stroke).len();
                    let left = l + cols.x(Column::Switches) + 4.0;
                    for (i, (sign, command, title, on)) in [
                        (
                            "+",
                            "shape.add_dash",
                            "Add a Dash or Gap",
                            has < bae_motion::shape_dash::DASHES.len(),
                        ),
                        ("−", "shape.remove_dash", "Remove a Dash or Gap", has > 0),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let b = Rect::from_min_size(
                            pos2(left + 18.0 * i as f32, rect.top()),
                            vec2(18.0, ROW_H),
                        );
                        let sense = if on { Sense::click() } else { Sense::hover() };
                        let bresp = ui
                            .interact(b, rid(command), sense)
                            .labeled(
                                egui::WidgetType::Button,
                                &bae_ui::a11y::context(&[&layer_ctx, label, tr(title)]),
                            )
                            .on_hover_text(tr(title));
                        ui.painter().text(
                            pos2(b.left() + 8.0, b.center().y),
                            Align2::CENTER_CENTER,
                            sign,
                            theme::body(),
                            if !on {
                                color::TEXT_DISABLED
                            } else if bresp.hovered() {
                                color::TEXT_STRONG
                            } else {
                                color::TEXT_DIM
                            },
                        );
                        if bresp.clicked() {
                            // Twirled open, so what was added shows (AE).
                            self.expanded.insert(id.clone());
                            cx.invoke_with(command, json!({ "strokes": [stroke] }));
                        }
                    }
                }
                // Text: "Animate:" (a new animator); an animator, a shape
                // layer's Contents: "Add:" (AE).
                let animator = id.strip_suffix("#animator");
                let contents = *id == format!("{layer}#contents");
                if (id.ends_with("#text") || animator.is_some() || contents)
                    && !query::is_locked(stage, layer)
                {
                    let title = if animator.is_some() || contents {
                        "Add:"
                    } else {
                        "Animate:"
                    };
                    let b = Rect::from_min_size(
                        pos2(l + cols.x(Column::Switches) + 4.0, rect.top()),
                        vec2(72.0, ROW_H),
                    );
                    let bresp = ui.interact(b, rid("animate"), Sense::click()).labeled(
                        egui::WidgetType::Button,
                        &bae_ui::a11y::context(&[&layer_ctx, tr(title)]),
                    );
                    ui.painter().text(
                        b.left_center(),
                        Align2::LEFT_CENTER,
                        format!("{} {}", tr(title), widgets::SUBMENU_ARROW),
                        theme::small(),
                        if bresp.hovered() {
                            color::TEXT_STRONG
                        } else {
                            color::TEXT_DIM
                        },
                    );
                    if bresp.clicked() && !layer_selected {
                        select_layer(session, stage, layer, egui::Modifiers::NONE);
                    }
                    let animator = animator.and_then(|a| PrimPath::new(a).ok());
                    crate::common::popup_menu(&bresp, &mut |ui| match &animator {
                        Some(a) => menus::animator_add_menu(ui, cx, a),
                        None if contents => {
                            let o = crate::tools::shared(cx.resources).lock().options.clone();
                            crate::tools::toolbar::add_menu_items(ui, cx, &o);
                        }
                        None => {
                            if let Some(n) = menus::catalog_entry("Animation", "Animate Text")
                                && let crate::catalog::Node::Submenu(sub) = n
                            {
                                menus::catalog_nodes(ui, cx, sub.children);
                            }
                        }
                    });
                }
            }
            RowKind::Prop { path, attr, label } => {
                self.prop_row(
                    ui, graph_ui, cx, session, info, cols, axis, row, layer, &layer_ctx, rect,
                    path, attr, label, now, key_rects,
                );
            }
            RowKind::Expression {
                path,
                attr,
                line,
                lines,
            } => {
                self.expression_row(
                    ui,
                    graph_ui,
                    cx,
                    session,
                    cols,
                    axis,
                    rect,
                    path,
                    attr,
                    row.depth,
                    layer,
                    &layer_ctx,
                    (*line, *lines),
                    last_visible,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prop_row(
        &mut self,
        ui: &mut Ui,
        graph_ui: &Ui,
        cx: &mut PanelContext<'_>,
        session: &SharedSession,
        info: &CompInfo,
        cols: &Cols,
        axis: &TimeAxis,
        row: &Row,
        layer: &PrimPath,
        layer_ctx: &str,
        rect: Rect,
        path: &PrimPath,
        attr: &str,
        label: &str,
        now: Time,
        key_rects: &mut Vec<(Rect, KeyRef)>,
    ) {
        let stage = cx.stage;
        let l = rect.left();
        let cy = rect.center().y;
        let spec = query::attr_spec(stage, path, attr)
            .cloned()
            .unwrap_or_default();
        let animated = spec.is_animated();
        let key_now = query::to_key_time(stage, path, now);
        let locked = query::locked_layer_of(stage, path).is_some();
        let id = ui.id().with(("prop", path.as_str(), attr));
        // What screen readers call this property: layer, shape group (when the
        // property is not on the layer itself), property (issue #128).
        let group = if path == layer {
            String::new()
        } else {
            query::display_name_of(stage, path)
        };
        let prop_name = bae_ui::a11y::context(&[layer_ctx, &group, tr(label)]);
        // Keyframe navigator (A/V columns).
        let nav_column = match cols.visible(Column::Keys) {
            true => Column::Keys,
            false => Column::Av,
        };
        if animated && (cols.visible(Column::Keys) || cols.visible(Column::Av)) {
            let nav = Rect::from_min_size(
                pos2(l + cols.x(nav_column), rect.top() + 1.0),
                vec2(3.0 * 13.0, ROW_H - 2.0),
            );
            // (One less than half a frame away is this frame's, the arrows go past it.)
            let here = query::key_near(stage, path, &spec.keyframes, key_now);
            let (from, to) = (
                key_now.min(here.unwrap_or(key_now)),
                key_now.max(here.unwrap_or(key_now)),
            );
            let prev = spec.keyframes.range(..from).next_back().map(|(t, _)| *t);
            let next = spec.keyframes.range(to + Time(1)..).next().map(|(t, _)| *t);
            let (has_prev, on_key, has_next) = (prev.is_some(), here.is_some(), next.is_some());
            let diamond = nav.min.x + 13.0..=nav.min.x + 26.0;
            let diamond = Rect::from_x_y_ranges(diamond, rect.y_range());
            let on_key = match locked {
                true => on_key,
                false => self.sweep(ui, diamond, Swept::Key, path, attr, on_key),
            };
            let mut child =
                ui.new_child(egui::UiBuilder::new().max_rect(nav).id_salt(id.with("nav")));
            match widgets::keyframe_nav_for(&mut child, has_prev, on_key, has_next, &prop_name) {
                Some(to @ (KeyNav::Prev | KeyNav::Next)) => {
                    if let Some(t) = if to == KeyNav::Prev { prev } else { next } {
                        let at = query::to_comp_time(stage, path, t);
                        session.lock().set_time(info, info.nearest_frame(at));
                    }
                }
                Some(KeyNav::Toggle) => {
                    // AE: one of several selected layers answers for all of them.
                    let peers = common::edit_peers(stage, session, path, attr);
                    let props = std::iter::once(path).chain(&peers).map(|p| (p, attr));
                    common::set_keys_here(cx, props, !on_key, now);
                }
                None => {}
            }
        }
        // Stopwatch + name: reserve one indent step on the left for the
        // expression disclosure arrow, and place the Graph Editor Set switch
        // between stopwatch and name when animated so icons never collide.
        let slot_x = tree_twirl_x(l, cols, row.depth);
        let mut sw_x = slot_x + TREE_INDENT_STEP;
        if animated {
            sw_x = sw_x.min((l + values_x(cols) - 40.0).max(l + cols.x(Column::Name) + 6.0));
        }
        let x = sw_x - 6.0;
        let sw = Rect::from_center_size(pos2(sw_x, cy), vec2(16.0, 16.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(sw).id_salt(id.with("sw")));
        // Another Project item in this pre-comp layer only.
        let media = bae_model::essential::media_property(stage, path, attr);
        // (Nor has an effect's layer one in AE.)
        let animatable = media.is_none()
            && (animated || crate::effects::layer_stage(stage, path, attr).is_none())
            && stage
                .prim(path)
                .is_some_and(|v| bae_model::schema::is_animatable(v.prim_type(), attr));
        #[cfg(test)]
        self.last_swept.push((
            path.clone(),
            attr.to_owned(),
            Rect::from_center_size(
                pos2(l + cols.x(nav_column) + 19.5, cy),
                vec2(13.0, rect.height()),
            ),
            sw,
        ));
        let mut on = animated;
        if animatable && !locked && !ui.input(|i| i.modifiers.alt) {
            on = self.sweep(ui, sw, Swept::Stopwatch, path, attr, animated);
        }
        if animatable && widgets::stopwatch_for(&mut child, &mut on, &prop_name).clicked() {
            if ui.input(|i| i.modifiers.alt) {
                crate::expr::add_or_remove(cx, session, path, attr);
            } else {
                // AE: one of several selected layers answers for all of them.
                let peers = common::edit_peers(stage, session, path, attr);
                let props = std::iter::once(path).chain(&peers).map(|p| (p, attr));
                common::set_stopwatches(cx, props, !animated, now);
            }
        }
        let name_color = if spec.expression.is_some() {
            color::TEXT_STRONG
        } else {
            color::TEXT
        };
        // Beside the stopwatch, each takes its cell of the row whole: a click
        // between two of them is not one on an empty place.
        let cell = |from: f32, to: f32| {
            Rect::from_min_max(pos2(x + from, rect.top()), pos2(x + to, rect.bottom()))
        };
        // The arrow of an expression, left of the stopwatch: its text (AE).
        let id_pair = (path.clone(), attr.to_owned());
        if spec.expression.is_some() {
            let open = session.lock().open_expressions.contains(&id_pair);
            let tw = Rect::from_center_size(pos2(x - 8.0, cy), vec2(12.0, 12.0));
            icons::paint(
                ui.painter(),
                tw,
                if open {
                    Icon::ChevronDown
                } else {
                    Icon::ChevronRight
                },
                color::ICON,
            );
            let twirl = ui
                .interact(cell(-17.0, -2.0), id.with("expression"), Sense::click())
                .labeled_toggle(
                    egui::WidgetType::CollapsingHeader,
                    &bae_ui::a11y::context(&[&prop_name, tr("Expression Text")]),
                    open,
                );
            #[cfg(test)]
            self.last_arrows
                .push((path.clone(), attr.to_owned(), tw.center()));
            if twirl.clicked() {
                let mut s = session.lock();
                if !s.open_expressions.remove(&id_pair) {
                    s.open_expressions.insert(id_pair.clone());
                }
            }
        }
        // Graph Editor Set switch (animated properties), between the stopwatch
        // and the name.
        let mut before_name = 14.0;
        if animated {
            let gs = Rect::from_center_size(pos2(x + 22.0, cy), vec2(14.0, 14.0));
            before_name = 30.0;
            let on = session.lock().graph_set.contains(&id_pair);
            let resp = ui
                .interact(
                    cell(14.0, before_name),
                    id.with("graph_set"),
                    Sense::click(),
                )
                .labeled_toggle(
                    egui::WidgetType::Checkbox,
                    &bae_ui::a11y::context(&[&prop_name, tr("Graph Editor Set")]),
                    on,
                );
            icons::paint(
                ui.painter(),
                gs.shrink(1.0),
                Icon::GraphEditor,
                if on {
                    color::ACCENT
                } else if resp.hovered() {
                    color::ICON
                } else {
                    color::ICON_DIM
                },
            );
            if resp.clicked() {
                let mut s = session.lock();
                if let Some(i) = s.graph_set.iter().position(|p| *p == id_pair) {
                    s.graph_set.remove(i);
                } else {
                    s.graph_set.push(id_pair.clone());
                }
            }
        }
        let name_x = x + if animated { 32.0 } else { 19.0 };
        // The values keep their place, the name gives way to them (AE).
        let marks = crate::origin::Marks::of(cx, path, attr);
        let name_text = widgets::clipped_name(
            &before_values(ui.painter(), cols, rect),
            pos2(name_x, cy),
            label,
            theme::body(),
            name_color,
            l + values_x(cols) - name_x - marks.width(),
        );
        // Clicking the name selects the property and its keyframes (AE); Shift or
        // Cmd/Ctrl adds it.
        let name_rect = Rect::from_min_max(
            pos2(x + before_name, rect.top()),
            pos2(
                (l + cols.x(Column::Switches) - 2.0).max(name_x + 4.0),
                rect.bottom(),
            ),
        );
        let selected_prop = session.lock().selected_props.contains(&id_pair);
        let nresp = ui
            .interact(name_rect, id.with("name"), Sense::click_and_drag())
            .labeled_toggle(egui::WidgetType::SelectableLabel, &prop_name, selected_prop);
        // Marks after the name (after the name's own response, so hovering
        // them shows whose): the source marker when a stronger sublayer
        // decides the value, an editing mark per person changing it now.
        marks.paint_after(
            ui,
            name_text.right() + 7.0,
            cy,
            name_rect.right() - 5.0,
            id.with("origin"),
        );
        // Dragged to the Essential Graphics panel, it is published there; to
        // Effects & Presets, it is saved in a preset.
        crate::drag_feedback::source(
            &nresp,
            || crate::drag_feedback::Ghost::of(&nresp, 1),
            || crate::essential_graphics::PropDrag {
                path: path.clone(),
                attr: attr.to_owned(),
                label: prop_name.clone(),
            },
        );
        let hide = nresp.clicked() && ui.input(|i| i.modifiers.alt && i.modifiers.shift);
        if hide {
            // AE: Alt/Opt+Shift-click hides the property from the outline.
            session
                .lock()
                .hidden_rows
                .entry(layer.clone())
                .or_default()
                .insert(crate::session::hidden_prop_key(path, attr));
        } else if nresp.clicked() && query::locked_layer_of(stage, path).is_none() {
            let mods = ui.input(|i| i.modifiers);
            let keys: Vec<KeyRef> = spec
                .keyframes
                .keys()
                .map(|t| KeyRef::new(path.clone(), attr, *t))
                .collect();
            let mut s = session.lock();
            if mods.shift || mods.command {
                if let Some(i) = s.selected_props.iter().position(|p| *p == id_pair) {
                    s.selected_props.remove(i);
                    s.selected_keys
                        .retain(|k| !(k.path == *path && k.attr == attr));
                } else {
                    s.selected_props.push(id_pair.clone());
                    for k in keys {
                        if !s.selected_keys.contains(&k) {
                            s.selected_keys.push(k);
                        }
                    }
                }
            } else {
                s.selected_props = vec![id_pair.clone()];
                s.selected_groups.clear();
                s.selected_effects.clear();
                s.selected_keys = keys;
                s.selected_layers = vec![layer.clone()];
            }
        }
        // Right-click: AE's property menu (Edit Value…, keyframes, Reset,
        // expressions …).
        if query::locked_layer_of(stage, path).is_none() {
            crate::common::context_menu(&nresp, &mut |ui| {
                menus::property_menu(ui, cx, session, path, attr, now, menus::MenuPlace::Timeline);
            });
        }
        // Value.
        let value = common::shown_panel_value(
            cx.resources,
            self.eval.get(cx.stage),
            stage,
            session,
            path,
            attr,
            now,
            Some(ui.ctx()),
        );
        if let Some(media) = &media {
            let vr = Rect::from_min_max(
                pos2(l + cols.x(Column::Switches), rect.top()),
                pos2(l + cols.end - 2.0, rect.bottom()),
            );
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(vr)
                    .layout(egui::Layout::left_to_right(egui::Align::Center))
                    .id_salt(id.with("val")),
            );
            common::media_picker(&mut child, cx, path, media, id.with("media"));
        } else if attr == "text:path" {
            // Path Options > Path: a popup of the layer's masks, even when unset.
            let vr = Rect::from_min_max(
                pos2(l + cols.x(Column::Switches), rect.top()),
                pos2(l + cols.end - 2.0, rect.bottom()),
            );
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(vr)
                    .layout(egui::Layout::left_to_right(egui::Align::Center))
                    .id_salt(id.with("val")),
            );
            common::text_path_picker(&mut child, cx, path, id.with("path"));
        } else if attr == "light:source" {
            // Environment light Source: a popup of the comp's 2D layers.
            let vr = Rect::from_min_max(
                pos2(l + cols.x(Column::Switches), rect.top()),
                pos2(l + cols.end - 2.0, rect.bottom()),
            );
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(vr)
                    .layout(egui::Layout::left_to_right(egui::Align::Center))
                    .id_salt(id.with("val")),
            );
            common::light_source_picker(&mut child, cx, path, id.with("source"));
        } else if attr == "clone:source" {
            let vr = Rect::from_min_max(
                pos2(l + cols.x(Column::Switches), rect.top()),
                pos2(l + cols.end - 2.0, rect.bottom()),
            );
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(vr)
                    .layout(egui::Layout::left_to_right(egui::Align::Center))
                    .id_salt(id.with("val")),
            );
            common::clone_source_picker(&mut child, cx, path, id.with("source"));
        } else if attr == "colors" {
            // A gradient's Colors: AE's "Edit Gradient..." opens the editor.
            let vr = Rect::from_min_max(
                pos2(l + cols.x(Column::Switches), rect.top()),
                pos2(l + cols.end - 2.0, rect.bottom()),
            );
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(vr)
                    .layout(egui::Layout::left_to_right(egui::Align::Center))
                    .id_salt(id.with("val")),
            );
            if widgets::link(&mut child, tr("Edit Gradient..."))
                .labeled(egui::WidgetType::Button, &prop_name)
                .clicked()
                && query::locked_layer_of(stage, path).is_none()
            {
                crate::dialogs::gradient_editor(cx, std::slice::from_ref(path), now);
            }
        } else if let Some(value) = value {
            // AE: Scale's and Size's chain opens the Switches column, the
            // value after it.
            let chained = query::chain_attr(stage, path, attr).is_some();
            let mut vr = Rect::from_min_max(
                pos2(l + cols.x(Column::Switches), rect.top()),
                pos2(l + cols.end - 2.0, rect.bottom()),
            );
            if chained {
                let chain = Rect::from_min_size(vr.min + vec2(2.0, 0.0), vec2(14.0, rect.height()));
                #[cfg(test)]
                self.last_chains
                    .push((path.clone(), attr.to_owned(), chain));
                common::chain_switch(
                    ui,
                    cx,
                    chain,
                    std::slice::from_ref(path),
                    attr,
                    now,
                    &prop_name,
                );
                vr.min.x += 18.0;
            }
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(vr)
                    .layout(egui::Layout::left_to_right(egui::Align::Center))
                    .id_salt(id.with("val")),
            );
            let dims = if common::is_3d(stage, layer) { 3 } else { 2 };
            // Choices (a text selector's Units, Based On, Mode, Shape): a dropdown.
            let options = match &value {
                bae_model::Value::Enum(_) => stage
                    .prim(path)
                    .and_then(|v| v.prim_type().cloned())
                    .and_then(|t| bae_model::schema::attr_def(&t, attr))
                    .map(|d| match attr {
                        // Overlap pins are not one of a pin's types to AE.
                        "pin_type" => d.options.strip_suffix(&["overlap"]).unwrap_or(d.options),
                        _ => d.options,
                    })
                    .unwrap_or_default(),
                _ => &[],
            };
            let expression = spec.expression.as_ref().is_some_and(|e| e.enabled);
            let style_edit = crate::layer_styles::edit(&mut child, id, path, attr, &value);
            let edit = if let Some(edit) = style_edit {
                edit
            } else if let Some(items) = crate::effects::popup_of(stage, path, attr) {
                // An effect's popup: AE's dropdown here too, its value the
                // 1-based item.
                let cur = value.as_f64().map_or(1, |n| n.round() as usize);
                let shown = items.get(cur.saturating_sub(1)).map_or("", String::as_str);
                let menu: Vec<Option<&str>> = items
                    .iter()
                    .map(|i| (!i.starts_with("(-")).then_some(i.as_str()))
                    .collect();
                match widgets::menu_dropdown(
                    &mut child,
                    id.with("fx_popup"),
                    shown,
                    &menu,
                    160.0,
                    &prop_name,
                ) {
                    Some(i) if i + 1 != cur => {
                        common::Edit::Commit(bae_model::Value::Int(i as i64 + 1))
                    }
                    _ => common::Edit::None,
                }
            } else if matches!(
                value,
                bae_model::Value::PrimRef(_) | bae_model::Value::String(_)
            ) && let Some((menu, first)) = crate::effects::layer_stage(stage, path, attr)
            {
                // An effect's layer: AE has its two menus here too.
                let layers = crate::effects::layer_choices(stage, path);
                let at = value.as_prim_ref();
                let at = at.and_then(|p| layers.iter().position(|(l, _)| l == p));
                let none = tr("None");
                let items: Vec<Option<&str>> = [Some(none), None]
                    .into_iter()
                    .chain(layers.iter().map(|(_, name)| Some(name.as_str())))
                    .collect();
                const WIDTH: f32 = 78.0;
                let picked = widgets::list_dropdown(
                    &mut child,
                    id.with("fx_layer"),
                    at.map_or(none, |i| layers[i].1.as_str()),
                    Some(at.map_or(0, |i| i + 2)),
                    &items,
                    WIDTH,
                    &prop_name,
                );
                let set = common::current_value(self.eval.get(cx.stage), stage, path, &menu, now);
                let read = set.map_or(first, |v| crate::effects::stage_number(Some(v))) as usize;
                let stages = bae_model::effect::LAYER_STAGES.map(|s| Some(tr(s)));
                let how = widgets::list_dropdown(
                    &mut child,
                    id.with("fx_layer_stage"),
                    stages[read - 1].unwrap_or_default(),
                    Some(read - 1),
                    &stages,
                    WIDTH,
                    &prop_name,
                );
                if let Some(i) = how.filter(|i| i + 1 != read) {
                    let to = common::Edit::Commit(bae_model::Value::Int(i as i64 + 1));
                    common::apply_edit(cx, session, path, &menu, now, to);
                }
                match picked {
                    Some(0) if at.is_some() => {
                        common::Edit::Commit(bae_model::Value::String(String::new()))
                    }
                    Some(i) if i >= 2 && at != Some(i - 2) => {
                        common::Edit::Commit(bae_model::Value::PrimRef(layers[i - 2].0.clone()))
                    }
                    _ => common::Edit::None,
                }
            } else if attr == crate::model_layers::CLIP
                && let Some(clips) = crate::model_layers::clips(stage, path)
            {
                let playing = crate::model_layers::playing(stage, path);
                let mut names = vec![tr("None")];
                names.extend(clips.iter().map(String::as_str));
                let mut sel =
                    (clips.iter().position(|c| playing.as_ref() == Some(c))).map_or(0, |i| i + 1);
                let before = sel;
                widgets::dropdown(&mut child, id.with("clip"), &mut sel, &names, 160.0)
                    .labeled_value(egui::WidgetType::ComboBox, &prop_name, names[sel]);
                if sel != before {
                    // The layer becomes as long as the animation (AE).
                    let clip = sel.checked_sub(1).map(|i| clips[i].clone());
                    let clip = clip.unwrap_or_default();
                    cx.invoke_with(
                        "layer.set_model_clip",
                        json!({"layers": [path], "clip": clip}),
                    );
                }
                common::Edit::None
            } else if let Some(choices) = common::int_choices(attr) {
                // AE's dropdowns stored as numbers (Off / On / Only, Iris
                // Shape); older projects stored the shadow switches as booleans.
                let cur = match &value {
                    bae_model::Value::Bool(on) => i64::from(*on),
                    v => v.as_f64().map_or(0, |n| n.round() as i64),
                };
                let names: Vec<&str> = choices.iter().map(|(_, n)| tr(n)).collect();
                let mut sel = choices.iter().position(|(v, _)| *v == cur).unwrap_or(0);
                let before = sel;
                widgets::dropdown(&mut child, id.with("int_choice"), &mut sel, &names, 160.0)
                    .labeled_value(egui::WidgetType::ComboBox, &prop_name, names[sel]);
                if sel != before {
                    common::Edit::Commit(bae_model::Value::Int(choices[sel].0))
                } else {
                    common::Edit::None
                }
            } else if let bae_model::Value::Bool(on) = value {
                // AE's timeline switches On/Off with hot text, not a checkbox.
                let text = tr(if on { "On" } else { "Off" });
                if widgets::link(&mut child, text)
                    .labeled_toggle(egui::WidgetType::Checkbox, &prop_name, on)
                    .clicked()
                {
                    common::Edit::Commit(bae_model::Value::Bool(!on))
                } else {
                    common::Edit::None
                }
            } else if let (bae_model::Value::Enum(cur), false) = (&value, options.is_empty()) {
                let names: Vec<&str> = options.iter().map(|o| option_label(attr, o)).collect();
                let mut sel = options.iter().position(|o| o == cur).unwrap_or(0);
                let before = sel;
                widgets::dropdown(&mut child, id.with("choice"), &mut sel, &names, 160.0)
                    .labeled_value(egui::WidgetType::ComboBox, &prop_name, names[sel]);
                if sel != before {
                    common::Edit::Commit(bae_model::Value::Enum(options[sel].into()))
                } else {
                    common::Edit::None
                }
            } else if let bae_model::Value::Time(t) = value {
                // Time Remap: the source time as hot timecode, a frame per point.
                // The dragged value is kept here until the release, like the
                // other hot numbers: another panel may drop the session's
                // live value first (the viewer on pointer-up).
                let rate = info.frame_rate;
                let scrub_key = id.with("time_scrub");
                let mut frames = child
                    .data(|d| d.get_temp::<f64>(scrub_key))
                    .unwrap_or(rate.time_to_frame(t) as f64);
                let display = |f: f64| widgets::timecode(f.round() as i64, rate.as_f64());
                let parse = |s: &str| {
                    widgets::TimeFormat::timecode(rate.as_f64())
                        .parse(s)
                        .map(|f| f as f64)
                };
                let resp = child
                    .push_id(id.with("ed"), |ui| {
                        ui.add(
                            widgets::HotNumber::new(&mut frames)
                                .tint(if expression {
                                    common::EXPRESSION_VALUE
                                } else {
                                    color::ACCENT
                                })
                                .speed(1.0)
                                .text(&display, &parse)
                                .label(&prop_name),
                        )
                    })
                    .inner;
                let to = bae_model::Value::Time(rate.frame_to_time(frames.round() as i64));
                if resp.drag_stopped_by(egui::PointerButton::Primary) {
                    child.data_mut(|d| d.remove::<f64>(scrub_key));
                    common::Edit::Commit(to)
                } else if resp.dragged_by(egui::PointerButton::Primary) {
                    child.data_mut(|d| d.insert_temp(scrub_key, frames));
                    common::Edit::Live(to)
                } else if resp.changed() {
                    common::Edit::Commit(to)
                } else {
                    common::Edit::None
                }
            } else {
                common::value_editor_styled(
                    &mut child,
                    id.with("ed"),
                    attr,
                    &value,
                    dims,
                    &prop_name,
                    common::under_expression(stage, path, attr, now, &value).as_ref(),
                    common::NumStyle {
                        unlinked: chained && !query::constrained(stage, path, attr),
                        range: common::value_range(stage, path, attr),
                        ..Default::default()
                    },
                )
            };
            common::apply_edit(cx, session, path, attr, now, edit);
            // AE: a right-click on the value shows the property name's menu. The
            // value widgets take the click, so read it from the pointer.
            let used = child.min_rect();
            let right_click = ui.input(|i| {
                i.pointer.secondary_clicked()
                    && i.pointer.interact_pos().is_some_and(|p| used.contains(p))
            });
            if query::locked_layer_of(stage, path).is_none() {
                let mut vresp = ui.interact(used, id.with("val_menu"), Sense::hover());
                if right_click {
                    vresp.flags |= egui::response::Flags::CLICKED;
                }
                crate::common::context_menu(&vresp, &mut |ui| {
                    menus::property_menu(
                        ui,
                        cx,
                        session,
                        path,
                        attr,
                        now,
                        menus::MenuPlace::Timeline,
                    );
                });
            }
        }
        // Keyframes (layer bar mode; the Graph Editor draws its own).
        if !self.graph_mode {
            self.key_track(
                graph_ui, cx, session, info, axis, rect, path, attr, &spec, &prop_name, key_rects,
            );
        }
    }

    /// An expression row: line 0 has "Expression: <property>", the Enable switch
    /// and the pick whip; the last line draws the field over all the lines.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn expression_row(
        &mut self,
        ui: &Ui,
        graph_ui: &Ui,
        cx: &mut PanelContext<'_>,
        session: &SharedSession,
        cols: &Cols,
        axis: &TimeAxis,
        rect: Rect,
        path: &PrimPath,
        attr: &str,
        depth: usize,
        layer: &PrimPath,
        layer_ctx: &str,
        (line, _lines): (usize, usize),
        _last_visible: bool,
    ) {
        let stage = cx.stage;
        let Some(expr) = query::attr_spec(stage, path, attr).and_then(|s| s.expression.clone())
        else {
            return;
        };
        let l = rect.left();
        let cy = rect.center().y;
        let three_d = common::is_3d(stage, layer);
        let prop = tr(&common::attr_label(None, attr, three_d)).to_owned();
        let name = bae_ui::a11y::context(&[layer_ctx, &prop]);
        let id = ui.id().with(("expr", path.as_str(), attr));
        let field_id = id.with("field");
        if line == 0 {
            let label_x = tree_twirl_x(l, cols, depth) + 17.0;
            widgets::clipped_text(
                ui.painter(),
                pos2(label_x, cy),
                &format!("{} {prop}", tr("Expression:")),
                theme::body(),
                color::TEXT,
                (l + cols.x(Column::Switches) - label_x - 4.0).max(0.0),
            );
            // Switches column: Enable Expression (= / ≠), pick whip.
            let ix = l + cols.x(Column::Switches);
            let eq = Rect::from_center_size(pos2(ix + SW / 2.0, cy), vec2(16.0, 16.0));
            // (Side by side and as high as the row, so there is nothing between them.)
            let cell = |from: f32, to: f32| {
                Rect::from_min_max(pos2(ix + from, rect.top()), pos2(ix + to, rect.bottom()))
            };
            let resp = ui
                .interact(cell(-0.5, 16.5), id.with("on"), Sense::click())
                .labeled_toggle(
                    egui::WidgetType::Checkbox,
                    &bae_ui::a11y::context(&[&name, tr("Enable Expression")]),
                    expr.enabled,
                );
            ui.painter().text(
                eq.center(),
                Align2::CENTER_CENTER,
                if expr.enabled { "=" } else { "≠" },
                theme::body(),
                if expr.enabled {
                    color::ACCENT
                } else {
                    color::TEXT_DIM
                },
            );
            if resp.clicked() {
                cx.invoke_with(
                    "attr.set_expression",
                    json!({"path": path, "attr": attr, "source": expr.source, "enabled": !expr.enabled}),
                );
            }
            resp.on_hover_text(tr("Enable Expression"));
            let whip = Rect::from_center_size(pos2(ix + SW * 1.5 + 2.0, cy), vec2(14.0, 14.0));
            icons::paint(ui.painter(), whip, Icon::Pickwhip, color::ICON);
            let tip = tr("Expression pick whip (insert reference to target)");
            let wresp = ui
                .interact(cell(16.5, 32.5), id.with("whip"), Sense::drag())
                .labeled(
                    egui::WidgetType::Button,
                    &bae_ui::a11y::context(&[&name, tip]),
                );
            #[cfg(test)]
            self.last_expr
                .push((path.clone(), attr.to_owned(), eq.center(), whip.center()));
            if ui.input(|i| i.pointer.primary_pressed()) && wresp.contains_pointer() {
                // The field loses focus on this press: keep its selection.
                self.expr_press = self.caret(path, attr);
            }
            if wresp.drag_started_by(egui::PointerButton::Primary) {
                let w = crate::expr::Whip {
                    path: path.clone(),
                    attr: attr.to_owned(),
                    insert: self.expr_press.take(),
                };
                egui::DragAndDrop::set_payload(ui.ctx(), w.clone());
                self.drag = Some(Drag::ExprWhip {
                    whip: w,
                    origin: whip.center(),
                });
            }
            wresp.on_hover_text(tip);
            // Expression language menu.
            let mr = Rect::from_center_size(pos2(ix + SW * 2.5 + 4.0, cy), vec2(16.0, 16.0));
            icons::paint(ui.painter(), mr, Icon::PlayCircle, color::ICON);
            let mtip = tr("Expression language menu");
            let mresp = ui
                .interact(cell(32.5, 50.0), id.with("lang"), Sense::click())
                .labeled(
                    egui::WidgetType::Button,
                    &bae_ui::a11y::context(&[&name, mtip]),
                );
            if ui.input(|i| i.pointer.primary_pressed()) && mresp.contains_pointer() {
                self.lang_press = Some((path.clone(), attr.to_owned(), self.caret(path, attr)));
            }
            let mut chosen = None;
            common::popup_menu(&mresp, &mut |ui| crate::expr_menu::ui(ui, &mut chosen));
            if let Some(item) = chosen {
                let insert = self
                    .lang_press
                    .take()
                    .filter(|(p, a, _)| p == path && a == attr)
                    .and_then(|(.., i)| i);
                insert_expression(cx, path, attr, &expr, insert, item);
            }
            mresp.on_hover_text(mtip);
            #[cfg(test)]
            self.last_lang
                .push((path.clone(), attr.to_owned(), mr.center()));
            // An error in this expression (the viewer's evaluation).
            let error = session
                .lock()
                .expr_errors
                .iter()
                .find(|e| e.prim == *path && e.attr == attr)
                .cloned();
            if let Some(e) = error {
                let wr = Rect::from_center_size(pos2(ix + SW * 3.5 + 6.0, cy), vec2(14.0, 14.0));
                icons::paint(ui.painter(), wr, Icon::Alert, crate::viewer::errors::YELLOW);
                let what =
                    tr("Indicates there is an error in the expression applied to this property.");
                ui.interact(wr, id.with("error"), Sense::hover())
                    .labeled(
                        egui::WidgetType::Label,
                        &bae_ui::a11y::context(&[&name, what]),
                    )
                    .on_hover_text(format!(
                        "{what}\n{}",
                        crate::viewer::errors::describe(stage, &e)
                    ));
            }
        }
        let ui = graph_ui;
        // Single-line compact expression preview in the graph area: clicking
        // opens the floating Expression Editor popup window.
        let field = Rect::from_min_max(
            pos2(axis.left + 4.0, rect.top() + 1.0),
            pos2(rect.right() - 4.0, rect.bottom() - 1.0),
        );
        let is_editing = self
            .expr_popup
            .as_ref()
            .is_some_and(|p| p.path == *path && p.attr == attr);
        let source = self
            .expr_popup
            .as_ref()
            .filter(|p| p.path == *path && p.attr == attr)
            .map_or(expr.source.as_str(), |p| p.draft.as_str());
        let error = expr
            .enabled
            .then(|| {
                crate::expr_menu::inline_error(ui, cx.resources, path, attr, source, &expr.source)
            })
            .flatten();
        let (_, text_color, bg_color) = crate::common::expression_style(cx.resources);
        let resp = ui
            .interact(field, field_id.with("preview"), Sense::click())
            .labeled(
                egui::WidgetType::Button,
                &bae_ui::a11y::context(&[&name, tr("Edit Expression")]),
            )
            .on_hover_cursor(CursorIcon::PointingHand);
        let hovered = resp.hovered();
        let stroke_color = if is_editing {
            color::ACCENT
        } else if hovered {
            color::DIVIDER
        } else {
            color::FIELD_BORDER
        };
        let p = ui.painter();
        p.rect(
            field,
            2.0,
            bg_color,
            Stroke::new(1.0, stroke_color),
            egui::StrokeKind::Inside,
        );

        let mut right_edge = field.right() - 4.0;
        let cy = field.center().y;
        // Compact "Edit" affordance on the right edge.
        let edit_label = tr("Edit");
        let edit_galley = p.layout_no_wrap(
            edit_label.to_owned(),
            theme::small(),
            if hovered || is_editing {
                color::TEXT_STRONG
            } else {
                color::TEXT_DIM
            },
        );
        let edit_w = edit_galley.size().x + 8.0;
        if right_edge - edit_w > field.left() + 40.0 {
            let badge = Rect::from_min_max(
                pos2(right_edge - edit_w, field.top() + 1.0),
                pos2(right_edge, field.bottom() - 1.0),
            );
            p.rect_filled(
                badge,
                2.0,
                if hovered || is_editing {
                    color::BUTTON_ON
                } else {
                    color::ROW
                },
            );
            p.galley(
                pos2(badge.left() + 4.0, cy - edit_galley.size().y * 0.5),
                edit_galley,
                color::TEXT,
            );
            right_edge = badge.left() - 4.0;
        }

        // Line count badge when the expression spans multiple lines.
        let line_count = source.bytes().filter(|b| *b == b'\n').count() + 1;
        if line_count > 1 {
            let count_text = tr("{n} lines").replace("{n}", &line_count.to_string());
            let count_galley = p.layout_no_wrap(count_text, theme::small(), color::TEXT_DIM);
            let count_w = count_galley.size().x + 6.0;
            if right_edge - count_w > field.left() + 48.0 {
                let badge = Rect::from_min_max(
                    pos2(right_edge - count_w, field.top() + 1.0),
                    pos2(right_edge, field.bottom() - 1.0),
                );
                p.rect_filled(badge, 2.0, color::PANEL);
                p.galley(
                    pos2(badge.left() + 3.0, cy - count_galley.size().y * 0.5),
                    count_galley,
                    color::TEXT_DIM,
                );
                right_edge = badge.left() - 6.0;
            }
        }

        // Inline one-line diagnostic preview on the right when enabled in preferences.
        if let Some(msg) = &error {
            let summary = msg.lines().next().unwrap_or(msg);
            let err_max = ((right_edge - field.left()) * 0.45).min(260.0);
            if err_max >= 48.0 {
                let err_galley = p.layout_no_wrap(
                    summary.to_owned(),
                    theme::small(),
                    crate::viewer::errors::YELLOW,
                );
                let err_w = err_galley.size().x.min(err_max);
                let err_x = right_edge - err_w;
                widgets::clipped_text(
                    p,
                    pos2(err_x, cy),
                    summary,
                    theme::small(),
                    crate::viewer::errors::YELLOW,
                    err_w,
                );
                right_edge = err_x - 8.0;
            }
        }

        // Monospace single-line summary of the expression source.
        let preview_text: String = if line_count <= 1 {
            source.to_owned()
        } else {
            source
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ↵ ")
        };
        let max_text_w = (right_edge - (field.left() + 6.0)).max(0.0);
        if max_text_w > 4.0 {
            let fg = if expr.enabled {
                text_color
            } else {
                color::TEXT_DIM
            };
            widgets::clipped_text(
                p,
                pos2(field.left() + 6.0, cy),
                &preview_text,
                egui::FontId::monospace(11.0),
                fg,
                max_text_w,
            );
        }

        let clicked = resp.clicked();
        if let Some(msg) = error {
            resp.on_hover_text(msg);
        }
        if clicked {
            self.open_expr_popup(cx, path, attr, &expr, false);
        }
    }

    /// The text and selection of `path.attr`'s field while it is being edited.
    fn caret(&self, path: &PrimPath, attr: &str) -> Option<crate::expr::Selection> {
        self.expr_caret
            .as_ref()
            .filter(|(p, a, ..)| p == path && a == attr)
            .map(|(_, _, t, r)| (t.clone(), r.clone()))
    }
}

/// Insert `text` (the language menu) at the selection of the field being
/// edited, or replace the expression.
fn insert_expression(
    cx: &mut PanelContext<'_>,
    path: &PrimPath,
    attr: &str,
    expr: &bae_model::Expression,
    insert: Option<crate::expr::Selection>,
    text: &str,
) {
    let source = match insert {
        Some((buf, sel)) => crate::expr::splice(&buf, &sel, text),
        None => text.to_owned(),
    };
    cx.invoke_with(
        "attr.set_expression",
        json!({"path": path, "attr": attr, "source": source, "enabled": expr.enabled}),
    );
}

/// The name of a choice token in the UI language. A table of its own: some of
/// these words read differently elsewhere in AE's Chinese UI (a text selector's
/// Intersect is 相交, a mask's 交集; its Add is 相加, the shape tools' 添加).
fn option_label(attr: &str, token: &str) -> &'static str {
    /// Shape paints' and puppet pins' menus, by property: some of their
    /// tokens have another name elsewhere.
    const SHAPES: [(&str, &str, &str, &str); 17] = [
        (
            "composite",
            "below",
            "Below Previous in Same Group",
            "在同组中前一个之下",
        ),
        (
            "composite",
            "above",
            "Above Previous in Same Group",
            "在同组中前一个之上",
        ),
        ("fill_rule", "non_zero", "Non-Zero Winding", "非零环绕"),
        ("fill_rule", "even_odd", "Even-Odd", "奇偶"),
        ("line_cap", "butt", "Butt Cap", "平头端点"),
        ("line_cap", "round", "Round Cap", "圆头端点"),
        ("line_cap", "projecting", "Projecting Cap", "矩形端点"),
        ("line_join", "miter", "Miter Join", "斜接连接"),
        ("line_join", "round", "Round Join", "圆角连接"),
        ("line_join", "bevel", "Bevel Join", "斜面连接"),
        ("taper:units", "percent", "Percent", "百分比"),
        ("", "pixels", "Pixels", "像素"),
        ("wave:units", "cycles", "Cycles", "周期"),
        // A puppet pin's Pin Type ($$$/AE/FreePin/Param/PinType/Types).
        ("pin_type", "position", "Position", "位置"),
        ("pin_type", "starch", "Starch", "扑粉"),
        ("pin_type", "bend", "Bend", "弯曲"),
        ("pin_type", "advanced", "Advanced", "高级"),
    ];
    const NAMES: [(&str, &str, &str); 43] = [
        // A paint stroke's Channels.
        ("rgba", "RGBA", "RGBA"),
        ("rgb", "RGB", "RGB"),
        ("alpha", "Alpha", "Alpha"),
        ("linear", "Linear", "线性"),
        ("radial", "Radial", "径向"),
        ("percentage", "Percentage", "百分比"),
        ("index", "Index", "索引"),
        ("characters", "Characters", "字符"),
        (
            "characters_excluding_spaces",
            "Characters Excluding Spaces",
            "不包含空格的字符",
        ),
        ("words", "Words", "词"),
        ("lines", "Lines", "行"),
        ("add", "Add", "相加"),
        ("subtract", "Subtract", "相减"),
        ("intersect", "Intersect", "相交"),
        ("min", "Min", "最小值"),
        ("max", "Max", "最大值"),
        ("difference", "Difference", "差值"),
        ("square", "Square", "正方形"),
        ("ramp_up", "Ramp Up", "上斜坡"),
        ("ramp_down", "Ramp Down", "下斜坡"),
        ("triangle", "Triangle", "三角形"),
        ("round", "Round", "圆形"),
        ("smooth", "Smooth", "平滑"),
        ("none", "None", "无"),
        // A model's animation at its end.
        ("hold", "Hold Last Frame", "停在最后一帧"),
        ("loop", "Start Over", "从头循环"),
        // Character Alignment ($$$/AE/BEE/LStr/0750).
        ("left_or_top", "Left or Top", "左侧或顶部"),
        ("center", "Center", "中心"),
        ("right_or_bottom", "Right or Bottom", "右侧或底部"),
        ("adjust_kerning", "Adjust Kerning", "调整字偶间距"),
        // Character Range ($$$/AE/BEE/LStr/0728).
        (
            "preserve_case_digits",
            "Preserve Case & Digits",
            "保留大小写及数位",
        ),
        ("full_unicode", "Full Unicode", "完整的 Unicode"),
        // Tracking Type ($$$/AE/BEE/LStr/0663).
        ("before_and_after", "Before & After", "之前和之后"),
        ("before", "Before", "之前"),
        ("after", "After", "之后"),
        // More Options > Anchor Point Grouping.
        ("character", "Character", "字符"),
        ("word", "Word", "词"),
        ("line", "Line", "行"),
        ("all", "All", "全部"),
        // More Options > Fill & Stroke ($$$/AE/BEE/LStr/0759).
        ("per_character", "Per Character Palette", "每字符调板"),
        (
            "all_fills_over_all_strokes",
            "All Fills Over All Strokes",
            "全部填充在全部描边之上",
        ),
        (
            "all_strokes_over_all_fills",
            "All Strokes Over All Fills",
            "全部描边在全部填充之上",
        ),
        (
            "inverse_square_clamped",
            "Inverse Square Clamped",
            "反向平方限制",
        ),
    ];
    let zh = bae_ui::i18n::lang() == bae_ui::i18n::Lang::Zh;
    SHAPES
        .iter()
        .find(|(a, t, ..)| *t == token && (a.is_empty() || *a == attr))
        .map(|(_, _, en, z)| (en, z))
        .or_else(|| {
            NAMES
                .iter()
                .find(|(t, ..)| *t == token)
                .map(|(_, en, z)| (en, z))
        })
        .map(|(en, z)| if zh { *z } else { *en })
        .or_else(|| super::modes::blend_mode_name(token))
        .unwrap_or_default()
}

/// The Frame Blending switch of a layer that has one (AE): pre-comps and
/// moving footage. The media importer writes a frame rate only for moving
/// footage; still and audio layers have no frames to mix.
pub(crate) fn frame_blending_switch(stage: &Stage, layer: &PrimPath) -> Option<FrameBlending> {
    let view = stage.prim(layer)?;
    let has_frames = match view.value("kind")?.as_str()? {
        "pre_comp" => true,
        "footage" => {
            let asset = stage.prim(view.value("source")?.as_prim_ref()?)?;
            let kind = asset.value("kind")?.as_str()?;
            kind == "sequence" || (kind == "footage" && asset.value("frame_rate").is_some())
        }
        _ => false,
    };
    has_frames.then(
        || match view.value("frame_blending").and_then(|v| v.as_str()) {
            Some("frame_mix") => FrameBlending::FrameMix,
            Some("pixel_motion") => FrameBlending::PixelMotion,
            _ => FrameBlending::Off,
        },
    )
}

/// `layer.set_parent` for a pick whip or Parent & Link choice with `mods`
/// held (AE): Shift moves the layers to the parent, Alt lets them jump
/// instead of staying where they are.
pub(super) fn parent_params(
    layers: &[PrimPath],
    parent: Option<&PrimPath>,
    now: Time,
    mods: egui::Modifiers,
) -> serde_json::Value {
    json!({
        "layers": layers,
        "parent": parent,
        "time": now,
        "keep_transform": !mods.alt,
        "move_to_parent": mods.shift && parent.is_some(),
    })
}

/// Room for a guide layer's mark between its type and its name.
const GUIDE_MARK_W: f32 = 16.0;

/// A guide layer's mark: two upright and two level guides that cross, in whole
/// pixels.
fn paint_guide_mark(painter: &egui::Painter, c: egui::Pos2) {
    use egui::emath::GuiRounding as _;
    let ppp = painter.ctx().pixels_per_point();
    let square = Rect::from_center_size(c, vec2(11.0, 11.0)).round_to_pixels(ppp);
    let (min, across) = (square.min, square.width());
    for at in [3.0, 7.0] {
        for (from, size) in [
            (vec2(at, 0.0), vec2(1.0, across)),
            (vec2(0.0, at), vec2(across, 1.0)),
        ] {
            let line = Rect::from_min_size(min + from, size).round_to_pixels(ppp);
            painter.rect_filled(line, 0.0, color::GUIDE_LAYER);
        }
    }
}

/// The layer's type as AE 26 shows it before the name: T for text, a star for
/// shapes, the color of a solid (a white one for adjustment layers), a hollow
/// square for nulls, the comp icon or that of what the footage is (colour bars for footage
/// whose file is `missing` or cannot be read).
fn paint_layer_type(
    painter: &egui::Painter,
    stage: &bae_model::Stage,
    layer: &PrimPath,
    c: egui::Pos2,
    missing: bool,
) {
    let kind = query::layer_kind(stage, layer).unwrap_or_default();
    let square = Rect::from_center_size(c, egui::vec2(12.0, 12.0));
    let source_color = || {
        stage
            .prim(layer)
            .and_then(|p| p.value("source").and_then(bae_model::Value::as_prim_ref))
            .and_then(|s| stage.prim(s))
            .and_then(|v| query::static_value(&v, "solid_color"))
            .and_then(|v| match v {
                bae_model::Value::Color(c) => Some(c),
                _ => None,
            })
    };
    let to32 = |c: [f64; 4]| {
        let u = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        egui::Color32::from_rgb(u(c[0]), u(c[1]), u(c[2]))
    };
    match kind.as_str() {
        "text" => icons::paint(painter, square.expand(0.5), Icon::TextLayer, color::ICON),
        "shape" => icons::paint(painter, square.expand(0.5), Icon::Star, color::ICON),
        "null" => {
            painter.rect_stroke(
                square.shrink(1.0),
                0.0,
                egui::Stroke::new(1.0, color::ICON),
                egui::StrokeKind::Inside,
            );
        }
        "solid" | "adjustment" => {
            let fill = if kind == "adjustment" {
                egui::Color32::WHITE
            } else {
                source_color().map_or(color::ICON, to32)
            };
            painter.rect_filled(square, 0.0, egui::Color32::BLACK);
            painter.rect_filled(square.shrink(1.0), 0.0, fill);
        }
        "pre_comp" => icons::paint(painter, square.expand(2.0), Icon::Composition, color::ICON),
        "footage" if missing => crate::footage_status::paint_icon(painter, square.expand(1.0)),
        "footage" | "audio" => {
            let source = stage.prim(layer);
            let source = source.and_then(|l| l.value("source")?.as_prim_ref().cloned());
            if let Some(item) = source.and_then(|s| stage.prim(&s)) {
                crate::item_icon::Media::of(&item).paint(painter, square.expand(2.0));
            }
        }
        _ => {}
    }
}

/// The rows from `anchor` to `id` when both are siblings of one layer
/// (masks, or items of one shape group), in outline order.
fn group_range(stage: &Stage, layer: &PrimPath, anchor: &str, id: &str) -> Option<Vec<String>> {
    let (a, b) = (
        crate::session::group_prim(anchor)?,
        crate::session::group_prim(id)?,
    );
    let parent = b.parent()?;
    if a.parent().as_ref() != Some(&parent) {
        return None;
    }
    let siblings = stage.children(&parent);
    let (i, j) = (
        siblings.iter().position(|p| *p == a)?,
        siblings.iter().position(|p| *p == b)?,
    );
    Some(
        siblings[i.min(j)..=i.max(j)]
            .iter()
            .filter(|p| !crate::masks::locked(stage, p))
            .map(|p| format!("{layer}#{p}"))
            .collect(),
    )
}

#[cfg(test)]
mod layer_render_time_tests {
    use super::*;

    #[test]
    fn layer_render_time_formatting_distinguishes_nonzero_sub_10us() {
        let unit = tr("ms");
        assert_eq!(
            format_layer_render_time(std::time::Duration::ZERO),
            format!("0.00 {unit}")
        );
        assert_eq!(
            format_layer_render_time(std::time::Duration::from_micros(4)),
            format!("< 0.01 {unit}")
        );
        assert_eq!(
            format_layer_render_time(std::time::Duration::from_micros(1250)),
            format!("1.25 {unit}")
        );
    }

    #[test]
    fn render_time_bar_scales_relative_to_slowest_layer_and_colors_by_budget() {
        let budget = std::time::Duration::from_secs_f64(1.0 / 60.0); // 16.67 ms
        let max = std::time::Duration::from_micros(7280);
        assert_eq!(
            render_time_bar(std::time::Duration::ZERO, max, budget),
            None
        );
        assert_eq!(
            render_time_bar(
                std::time::Duration::from_millis(1),
                std::time::Duration::ZERO,
                budget
            ),
            None
        );

        let (fast_ratio, fast_color) =
            render_time_bar(std::time::Duration::from_micros(780), max, budget).unwrap();
        let (mid_ratio, mid_color) =
            render_time_bar(std::time::Duration::from_micros(2590), max, budget).unwrap();
        let (max_ratio, max_color) = render_time_bar(max, max, budget).unwrap();

        assert!((fast_ratio - (0.78 / 7.28)).abs() < 1e-3);
        assert!((mid_ratio - (2.59 / 7.28)).abs() < 1e-3);
        assert!((max_ratio - 1.0).abs() < 1e-5);
        // Smooth AE 2026 heat ramp shifts from cool teal-green toward warm gold.
        assert!(fast_color.r() < mid_color.r() && mid_color.r() < max_color.r());
        assert!(fast_color.b() > max_color.b());
    }
}

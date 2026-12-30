//! Floating resizable Expression Editor popup window, opened from the
//! Timeline's compact single-line expression preview row, `Alt+Click` on a
//! stopwatch, `Add Expression` (`Alt+Shift+=`), or `Edit Expression`.

use super::*;

/// Open expression editor popup state owned by [`TimelinePanel`].
#[derive(Clone, Debug)]
pub(super) struct ExprPopup {
    pub path: PrimPath,
    pub attr: String,
    pub draft: String,
    /// Stored source when opened or last applied, used to detect external
    /// updates (pick whip, undo, collaborator edits).
    pub base: String,
    pub enabled: bool,
    /// Stored `enabled` flag when opened or last applied.
    pub base_enabled: bool,
    /// Caret / selection range (character indices) inside `draft`.
    pub caret: Option<std::ops::Range<usize>>,
    /// Request focus on the code editor on the next frame.
    pub focus: bool,
    /// Select all text when focusing (used right after adding an expression).
    pub select_all: bool,
}

impl ExprPopup {
    pub(super) fn new(
        path: PrimPath,
        attr: String,
        expr: &bae_model::Expression,
        select_all: bool,
    ) -> Self {
        Self {
            path,
            attr,
            draft: expr.source.clone(),
            base: expr.source.clone(),
            enabled: expr.enabled,
            base_enabled: expr.enabled,
            caret: None,
            focus: true,
            select_all,
        }
    }

    pub(super) fn is_dirty(&self) -> bool {
        self.draft != self.base || self.enabled != self.base_enabled
    }

    fn commit(&mut self, cx: &mut PanelContext<'_>) {
        if self.is_dirty() {
            cx.invoke_with(
                "attr.set_expression",
                json!({
                    "path": self.path,
                    "attr": self.attr,
                    "source": self.draft,
                    "enabled": self.enabled,
                }),
            );
            self.base = self.draft.clone();
            self.base_enabled = self.enabled;
        }
    }
}

/// Property title for the popup window bar (`Layer · Property`).
fn popup_title(stage: &Stage, path: &PrimPath, attr: &str) -> String {
    let owner = query::display_name_of(stage, path);
    let prop = crate::props::prop_label(stage, path, attr).unwrap_or_else(|| attr.to_owned());
    format!("{} — {owner} · {prop}", tr("Expression Editor"))
}

impl TimelinePanel {
    /// Opens the Expression Editor popup for `(path, attr)`. If another
    /// property's popup is currently open with unsaved edits, commits it first
    /// so work is not lost.
    pub(super) fn open_expr_popup(
        &mut self,
        cx: &mut PanelContext<'_>,
        path: &PrimPath,
        attr: &str,
        expr: &bae_model::Expression,
        select_all: bool,
    ) {
        if let Some(existing) = &mut self.expr_popup {
            if existing.path == *path && existing.attr == attr {
                existing.focus = true;
                if select_all {
                    existing.select_all = true;
                }
                return;
            }
            existing.commit(cx);
        }
        self.expr_popup = Some(ExprPopup::new(
            path.clone(),
            attr.to_owned(),
            expr,
            select_all,
        ));
    }

    /// Consumes `session.focus_expression` (from Add Expression, Alt+Click
    /// stopwatch, or Edit Expression) and draws the floating Expression Editor
    /// popup window if open.
    pub(super) fn show_expr_popup(
        &mut self,
        ctx: &egui::Context,
        cx: &mut PanelContext<'_>,
        session: &SharedSession,
    ) {
        // Consume any pending focus_expression request targeting this stage.
        let pending = {
            let mut s = session.lock();
            match &s.focus_expression {
                Some((_, _, at)) if at.elapsed() > std::time::Duration::from_secs(1) => {
                    s.focus_expression = None;
                    None
                }
                Some((p, a, _))
                    if query::attr_spec(cx.stage, p, a)
                        .is_some_and(|sp| sp.expression.is_some()) =>
                {
                    s.focus_expression.take().map(|(p, a, _)| (p, a))
                }
                _ => None,
            }
        };
        if let Some((path, attr)) = pending
            && let Some(expr) =
                query::attr_spec(cx.stage, &path, &attr).and_then(|s| s.expression.clone())
        {
            self.open_expr_popup(cx, &path, &attr, &expr, true);
        }

        let Some(mut popup) = self.expr_popup.take() else {
            return;
        };

        // Sync with external changes (pick whip, timeline menu, undo, delete).
        let Some(expr) =
            query::attr_spec(cx.stage, &popup.path, &popup.attr).and_then(|s| s.expression.clone())
        else {
            self.expr_caret = None;
            return;
        };
        if expr.source != popup.base {
            popup.draft = expr.source.clone();
            popup.base = expr.source.clone();
            popup.enabled = expr.enabled;
            popup.base_enabled = expr.enabled;
            popup.caret = None;
            popup.focus = true;
            popup.select_all = false;
        } else if expr.enabled != popup.base_enabled {
            popup.enabled = expr.enabled;
            popup.base_enabled = expr.enabled;
        }

        let field_id = Id::new(("expr_popup_field", &popup.path, &popup.attr));
        let just_focused = popup.focus;
        if popup.focus {
            let mut state = egui::text_edit::TextEditState::load(ctx, field_id).unwrap_or_default();
            let len = popup.draft.chars().count();
            let range = if popup.select_all {
                0..len
            } else if let Some(r) = &popup.caret {
                r.clone()
            } else {
                len..len
            };
            state
                .cursor
                .set_char_range(Some(egui::text::CCursorRange::two(
                    egui::text::CCursor::new(range.start),
                    egui::text::CCursor::new(range.end),
                )));
            state.store(ctx, field_id);
            ctx.memory_mut(|m| m.request_focus(field_id));
            popup.caret = Some(range.clone());
            self.expr_caret = Some((
                popup.path.clone(),
                popup.attr.clone(),
                popup.draft.clone(),
                range,
            ));
        }
        let has_focus = ctx.memory(|m| m.has_focus(field_id));
        // Consume commit shortcuts before TextEdit sees Enter so no stray
        // newline is inserted (unless an autocomplete list is open for Enter).
        let list_open = crate::expr_menu::assist::has_list(ctx, field_id);
        let commit_key = has_focus
            && ctx.input_mut(|i| {
                (!list_open && bae_ui::keymap::consume_pad_enter(i, egui::Modifiers::NONE))
                    || i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter)
            });

        let title = popup_title(cx.stage, &popup.path, &popup.attr);
        let window_id = Id::new("bae-expression-editor-popup");
        let screen = ctx.content_rect();
        let default_size = vec2(560.0, 320.0);
        let default_pos = pos2(
            (screen.center().x - default_size.x * 0.5).max(screen.left() + 16.0),
            (screen.center().y - default_size.y * 0.55).max(screen.top() + 48.0),
        );

        let mut window_open = true;
        let mut do_apply = false;
        let mut do_ok = commit_key;
        let mut do_cancel = false;
        let mut was_sizing_pass = false;

        let (_, _, editor_bg) = crate::common::expression_style(cx.resources);
        let frame = egui::Frame::new()
            .fill(color::PANEL)
            .stroke(Stroke::new(1.0, color::FLOATING_EDGE))
            .corner_radius(6)
            .inner_margin(egui::Margin::same(10));

        egui::Window::new(title)
            .id(window_id)
            .order(egui::Order::Foreground)
            .open(&mut window_open)
            .collapsible(false)
            .resizable(true)
            .default_size(default_size)
            .min_size(vec2(360.0, 200.0))
            .default_pos(default_pos)
            .frame(frame)
            .show(ctx, |ui| {
                // Top toolbar: Enable toggle, Language menu, line count & modified badge.
                let mut lang_menu_open = false;
                ui.horizontal(|ui| {
                    let eq_label = if popup.enabled { "=" } else { "≠" };
                    let toggle = ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(format!(
                                    "{eq_label} {}",
                                    tr("Enable Expression")
                                ))
                                .font(theme::small())
                                .color(if popup.enabled {
                                    color::ACCENT
                                } else {
                                    color::TEXT_DIM
                                }),
                            )
                            .fill(if popup.enabled {
                                color::BUTTON_ON
                            } else {
                                color::FIELD
                            }),
                        )
                        .labeled_toggle(
                            egui::WidgetType::Checkbox,
                            tr("Enable Expression"),
                            popup.enabled,
                        );
                    if toggle.clicked() {
                        popup.enabled = !popup.enabled;
                    }

                    let menu_btn = ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(format!(
                                    "▸ {}",
                                    tr("Expression language menu")
                                ))
                                .font(theme::small()),
                            )
                            .fill(color::FIELD),
                        )
                        .labeled(egui::WidgetType::Button, tr("Expression language menu"));
                    let mut chosen = None;
                    common::popup_menu(&menu_btn, &mut |ui| {
                        lang_menu_open = true;
                        crate::expr_menu::ui(ui, &mut chosen);
                    });
                    if let Some(item) = chosen {
                        let range = popup.caret.clone().unwrap_or_else(|| {
                            let end = popup.draft.chars().count();
                            end..end
                        });
                        let new_caret = range.start + item.chars().count();
                        popup.draft = crate::expr::splice(&popup.draft, &range, item);
                        let mut state = egui::text_edit::TextEditState::load(ui.ctx(), field_id)
                            .unwrap_or_default();
                        state
                            .cursor
                            .set_char_range(Some(egui::text::CCursorRange::one(
                                egui::text::CCursor::new(new_caret),
                            )));
                        state.store(ui.ctx(), field_id);
                        popup.caret = Some(new_caret..new_caret);
                        popup.focus = true;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let line_count = popup.draft.bytes().filter(|b| *b == b'\n').count() + 1;
                        let lines_text = tr("{n} lines").replace("{n}", &line_count.to_string());
                        ui.label(
                            egui::RichText::new(lines_text)
                                .font(theme::small())
                                .color(color::TEXT_DIM),
                        );
                        if popup.is_dirty() {
                            ui.label(
                                egui::RichText::new(format!("● {}", tr("Modified")))
                                    .font(theme::small())
                                    .color(color::ACCENT),
                            );
                        }
                    });
                });

                ui.add_space(4.0);

                // Check diagnostic ahead of editor height reservation.
                let error = popup
                    .enabled
                    .then(|| {
                        crate::expr_menu::inline_error(
                            ui,
                            cx.resources,
                            &popup.path,
                            &popup.attr,
                            &popup.draft,
                            &expr.source,
                        )
                    })
                    .flatten();
                let error_h = if error.is_some() { 24.0 } else { 0.0 };
                let footer_h = 30.0;
                let editor_h = (ui.available_height() - error_h - footer_h).max(110.0);
                let (editor_frame, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), editor_h), Sense::hover());

                // Frame around the code editor.
                let editor_focused = ui.memory(|m| m.has_focus(field_id));
                ui.painter().rect(
                    editor_frame,
                    3.0,
                    editor_bg,
                    Stroke::new(
                        1.0,
                        if editor_focused {
                            color::FOCUS
                        } else {
                            color::FIELD_BORDER
                        },
                    ),
                    egui::StrokeKind::Inside,
                );

                let inner_rect = editor_frame.shrink2(vec2(2.0, 2.0));
                let visible_rows = (inner_rect.height() / ROW_H).floor().max(4.0) as usize;
                let shown = crate::expr_menu::assist::show(
                    ui,
                    cx.resources,
                    inner_rect,
                    field_id,
                    &mut popup.draft,
                    Some(visible_rows),
                );
                let _ = shown
                    .response
                    .response
                    .labeled(egui::WidgetType::TextEdit, tr("Expression"));

                if ui.is_sizing_pass() {
                    was_sizing_pass = true;
                } else {
                    if just_focused {
                        ui.memory_mut(|m| m.request_focus(field_id));
                    }
                    if let Some(c) = shown
                        .cursor_range
                        .or_else(|| shown.state.cursor.char_range())
                    {
                        let (a, b): (usize, usize) =
                            (c.primary.index.into(), c.secondary.index.into());
                        let range = a.min(b)..a.max(b);
                        popup.caret = Some(range.clone());
                        self.expr_caret = Some((
                            popup.path.clone(),
                            popup.attr.clone(),
                            popup.draft.clone(),
                            range,
                        ));
                    }
                }

                // Escape closes the popup only if assist::show did not consume it
                // to dismiss autocomplete / call signature hints.
                if !ui.is_sizing_pass()
                    && !lang_menu_open
                    && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
                {
                    do_cancel = true;
                }

                if let Some(msg) = error {
                    ui.add_space(4.0);
                    let (err_rect, _) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::hover());
                    crate::expr_menu::error_line(ui, err_rect, &msg);
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let hint = if cfg!(target_os = "macos") {
                        tr("Cmd+Enter Apply & Close · Esc Cancel")
                    } else {
                        tr("Ctrl+Enter Apply & Close · Esc Cancel")
                    };
                    ui.label(
                        egui::RichText::new(hint)
                            .font(theme::small())
                            .color(color::TEXT_DIM),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ok = ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new(tr("OK")).color(color::ON_ACCENT),
                                )
                                .fill(color::TOOL_SELECTED)
                                .min_size(vec2(64.0, 22.0)),
                            )
                            .labeled(egui::WidgetType::Button, tr("OK"));
                        if ok.clicked() {
                            do_ok = true;
                        }
                        let apply = ui
                            .add_enabled(
                                popup.is_dirty(),
                                egui::Button::new(tr("Apply")).min_size(vec2(64.0, 22.0)),
                            )
                            .labeled(egui::WidgetType::Button, tr("Apply"));
                        if apply.clicked() {
                            do_apply = true;
                        }
                        let cancel = ui
                            .add(egui::Button::new(tr("Cancel")).min_size(vec2(64.0, 22.0)))
                            .labeled(egui::WidgetType::Button, tr("Cancel"));
                        if cancel.clicked() {
                            do_cancel = true;
                        }
                    });
                });
            });

        if just_focused {
            ctx.move_to_top(egui::LayerId::new(egui::Order::Foreground, window_id));
            if !was_sizing_pass && !ctx.will_discard() {
                popup.focus = false;
                popup.select_all = false;
            }
        }

        if do_ok {
            popup.commit(cx);
            self.expr_caret = None;
        } else if do_cancel || !window_open {
            self.expr_caret = None;
        } else {
            if do_apply {
                popup.commit(cx);
                popup.focus = true;
            }
            self.expr_popup = Some(popup);
        }
    }
}

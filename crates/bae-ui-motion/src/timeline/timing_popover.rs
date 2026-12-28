//! Interactive breakdown popovers for Frame Render Time (Timeline footer) and
//! per-layer Render Time (Timeline Render Time column), helping users see
//! exactly where each frame's time goes and what to optimize.

use std::collections::HashMap;
use std::time::Duration;

use bae_model::{PrimPath, Stage};
use bae_motion::query;
use bae_ui::theme::{self, color};
use bae_ui::tr;
use egui::{Align2, Color32, Rect, RectAlign, Response, Stroke, Ui, vec2};

use crate::frame_cost::{FrameTimingBreakdown, LayerTimingBreakdown};

const COLOR_EVAL: Color32 = Color32::from_rgb(0x4f, 0xc3, 0xf7);
const COLOR_SHUTTER: Color32 = Color32::from_rgb(0xff, 0xb7, 0x4d);
const COLOR_PREP: Color32 = Color32::from_rgb(0xba, 0x68, 0xc8);
const COLOR_PLAN: Color32 = Color32::from_rgb(0x90, 0xa4, 0xae);
const COLOR_CPU: Color32 = Color32::from_rgb(0x64, 0xb5, 0xf6);
const COLOR_GPU: Color32 = Color32::from_rgb(0x5d, 0xd9, 0xae);

const BUDGET_OK: Color32 = Color32::from_rgb(0x5d, 0xd9, 0xae);
const BUDGET_WARN: Color32 = Color32::from_rgb(0xff, 0xb7, 0x4d);
const BUDGET_OVER: Color32 = Color32::from_rgb(0xef, 0x6c, 0x6c);

fn format_ms(d: Duration) -> String {
    let unit = tr("ms");
    let ms = d.as_secs_f64() * 1000.0;
    if d.is_zero() {
        format!("0.00 {unit}")
    } else if ms < 0.01 {
        format!("< 0.01 {unit}")
    } else if ms < 100.0 {
        format!("{ms:.2} {unit}")
    } else {
        format!("{ms:.1} {unit}")
    }
}

fn pct(part: Duration, total: Duration) -> String {
    let t = total.as_secs_f64();
    if t <= 0.0 {
        return "0%".into();
    }
    let p = (part.as_secs_f64() / t * 100.0).clamp(0.0, 999.0);
    if p > 0.0 && p < 1.0 {
        "<1%".into()
    } else {
        format!("{p:.0}%")
    }
}

fn popup_frame(ui: &Ui) -> egui::Frame {
    egui::Frame::popup(ui.style())
        .corner_radius(8)
        .stroke(Stroke::new(1.0, color::TAB_SEPARATOR))
        .inner_margin(egui::Margin::same(10))
}

/// Paints a compact horizontal stacked bar representing proportional stage costs.
fn paint_stacked_bar(ui: &mut Ui, width: f32, total: Duration, segments: &[(Duration, Color32)]) {
    let (rect, _) = ui.allocate_exact_size(vec2(width, 6.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 3.0, color::ROW);
    let total_s = total.as_secs_f64();
    if total_s <= 0.0 {
        return;
    }
    let mut x = rect.left();
    for &(dur, col) in segments {
        let frac = (dur.as_secs_f64() / total_s).clamp(0.0, 1.0) as f32;
        if frac <= 0.0 {
            continue;
        }
        let w = (rect.width() * frac).max(2.0).min(rect.right() - x);
        if w <= 0.0 {
            break;
        }
        let seg = Rect::from_min_size(egui::pos2(x, rect.top()), vec2(w, rect.height()));
        p.rect_filled(seg, 2.0, col);
        x += w;
    }
}

fn stage_row(
    ui: &mut Ui,
    width: f32,
    swatch: Color32,
    label: &str,
    dur: Duration,
    total: Duration,
) {
    let (rect, _) = ui.allocate_exact_size(vec2(width, 18.0), egui::Sense::hover());
    let p = ui.painter();
    let cy = rect.center().y;
    p.rect_filled(
        Rect::from_center_size(egui::pos2(rect.left() + 4.0, cy), vec2(7.0, 7.0)),
        2.0,
        swatch,
    );
    let pct_text = pct(dur, total);
    let ms_text = format_ms(dur);
    let pct_w = 34.0;
    let ms_w = 72.0;
    let label_max = (rect.width() - 14.0 - pct_w - ms_w).max(40.0);
    bae_ui::widgets::clipped_text(
        p,
        egui::pos2(rect.left() + 13.0, cy),
        label,
        theme::small(),
        if dur.is_zero() {
            color::TEXT_DIM
        } else {
            color::TEXT
        },
        label_max,
    );
    p.text(
        egui::pos2(rect.right() - pct_w - 4.0, cy),
        Align2::RIGHT_CENTER,
        ms_text,
        theme::small(),
        if dur.is_zero() {
            color::TEXT_DIM
        } else {
            color::TEXT_STRONG
        },
    );
    p.text(
        egui::pos2(rect.right(), cy),
        Align2::RIGHT_CENTER,
        pct_text,
        theme::small(),
        color::TEXT_DIM,
    );
}

fn summary_row(ui: &mut Ui, width: f32, label: &str, value: &str, value_color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(width, 18.0), egui::Sense::hover());
    let p = ui.painter();
    let cy = rect.center().y;
    p.text(
        egui::pos2(rect.left(), cy),
        Align2::LEFT_CENTER,
        label,
        theme::small(),
        color::TEXT_DIM,
    );
    p.text(
        egui::pos2(rect.right(), cy),
        Align2::RIGHT_CENTER,
        value,
        theme::small(),
        value_color,
    );
}

/// Clickable popover anchored to the Timeline footer's Frame Render Time readout.
#[allow(clippy::too_many_arguments)]
pub(super) fn show_frame_breakdown(
    ui: &Ui,
    button: &Response,
    comp: &PrimPath,
    fps: f64,
    frame_time: Option<Duration>,
    breakdown: Option<FrameTimingBreakdown>,
    layer_breakdowns: &HashMap<PrimPath, LayerTimingBreakdown>,
    stage: &Stage,
) {
    let id = ui.id().with(("frame_render_time_popover", comp));
    let width = 300.0;
    egui::Popup::from_toggle_button_response(button)
        .id(id)
        .align(RectAlign::TOP_START)
        .frame(popup_frame(ui))
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 4.0;

            let total = breakdown
                .map(|b| b.total())
                .or(frame_time)
                .unwrap_or(Duration::ZERO);
            let budget = Duration::from_secs_f64(1.0 / fps.max(1.0));
            let budget_color = if total <= budget {
                BUDGET_OK
            } else if total <= budget * 2 {
                BUDGET_WARN
            } else {
                BUDGET_OVER
            };

            // Title + total + real-time budget comparison.
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr("Frame Render Time Breakdown"))
                        .font(theme::body())
                        .color(color::TEXT_STRONG)
                        .strong(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format_ms(total))
                            .font(theme::body())
                            .color(budget_color)
                            .strong(),
                    );
                });
            });
            ui.label(
                egui::RichText::new(format!(
                    "{}: {} ({:.0} fps)",
                    tr("Real-time budget"),
                    format_ms(budget),
                    fps
                ))
                .font(theme::small())
                .color(color::TEXT_DIM),
            );

            let Some(b) = breakdown else {
                ui.separator();
                ui.label(
                    egui::RichText::new(tr("Play or scrub a frame to capture stage timings."))
                        .font(theme::small())
                        .color(color::TEXT_DIM),
                );
                return;
            };

            paint_stacked_bar(
                ui,
                width,
                total,
                &[
                    (b.eval, COLOR_EVAL),
                    (b.shutter_eval, COLOR_SHUTTER),
                    (b.prep, COLOR_PREP),
                    (b.plan, COLOR_PLAN),
                    (b.render_cpu, COLOR_CPU),
                    (b.render_gpu, COLOR_GPU),
                ],
            );
            ui.add_space(2.0);

            stage_row(
                ui,
                width,
                COLOR_EVAL,
                tr("Expressions & Animation"),
                b.eval,
                total,
            );
            let shutter_label = if b.shutter_samples > 0 {
                format!("{} (×{})", tr("Motion Blur Eval"), b.shutter_samples)
            } else {
                tr("Motion Blur Eval").to_owned()
            };
            if b.shutter_samples > 0 || !b.shutter_eval.is_zero() {
                stage_row(
                    ui,
                    width,
                    COLOR_SHUTTER,
                    &shutter_label,
                    b.shutter_eval,
                    total,
                );
            }
            stage_row(
                ui,
                width,
                COLOR_PREP,
                tr("Layer & Audio Prep"),
                b.prep,
                total,
            );
            stage_row(
                ui,
                width,
                COLOR_PLAN,
                tr("Render Graph Planning"),
                b.plan,
                total,
            );
            stage_row(
                ui,
                width,
                COLOR_CPU,
                tr("CPU Encoding & Raster"),
                b.render_cpu,
                total,
            );
            stage_row(
                ui,
                width,
                COLOR_GPU,
                tr("GPU Execution"),
                b.render_gpu,
                total,
            );

            // Compare sum of per-layer timings vs whole-frame total.
            let mut comp_layers: Vec<(&PrimPath, LayerTimingBreakdown)> = layer_breakdowns
                .iter()
                .filter(|(p, _)| comp.is_prefix_of(p))
                .map(|(p, lb)| (p, *lb))
                .collect();
            let layers_sum: Duration = comp_layers.iter().map(|(_, lb)| lb.total()).sum();

            ui.separator();
            summary_row(
                ui,
                width,
                tr("Layers Sum"),
                &format_ms(layers_sum),
                color::TEXT,
            );
            if total >= layers_sum {
                summary_row(
                    ui,
                    width,
                    tr("Comp / Pipeline Overhead"),
                    &format_ms(total - layers_sum),
                    color::TEXT_DIM,
                );
            } else {
                summary_row(
                    ui,
                    width,
                    tr("GPU Overlap / Parallelism"),
                    &format!("-{}", format_ms(layers_sum - total)),
                    color::TEXT_DIM,
                );
            }

            // Top 5 most expensive layers with dominant-stage tags.
            comp_layers.sort_by_key(|a| std::cmp::Reverse(a.1.total()));
            comp_layers.retain(|(_, lb)| !lb.total().is_zero());
            if !comp_layers.is_empty() {
                ui.separator();
                ui.label(
                    egui::RichText::new(tr("Top Layers"))
                        .font(theme::small())
                        .color(color::TEXT_STRONG)
                        .strong(),
                );
                for (layer_path, lb) in comp_layers.into_iter().take(5) {
                    let name = query::display_name_of(stage, layer_path);
                    let tag = tr(lb.dominant_stage_key());
                    let label = format!("{name}  [{tag}]");
                    let swatch = match lb.dominant_stage_key() {
                        "Expressions" => COLOR_EVAL,
                        "Motion Blur" => COLOR_SHUTTER,
                        "Layer Prep" => COLOR_PREP,
                        "CPU Raster" => COLOR_CPU,
                        _ => COLOR_GPU,
                    };
                    stage_row(ui, width, swatch, &label, lb.total(), total);
                }
            }
        });
}

/// Clickable popover anchored to an individual layer's Render Time cell.
pub(super) fn show_layer_breakdown(
    ui: &Ui,
    cell_resp: &Response,
    layer: &PrimPath,
    layer_name: &str,
    frame_total: Option<Duration>,
    elapsed: Duration,
    breakdown: Option<LayerTimingBreakdown>,
) {
    let id = ui.id().with(("layer_render_time_popover", layer));
    let width = 276.0;
    egui::Popup::from_toggle_button_response(cell_resp)
        .id(id)
        .align(RectAlign::BOTTOM_END)
        .frame(popup_frame(ui))
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_width(width);
            ui.spacing_mut().item_spacing.y = 4.0;

            let total = breakdown.map_or(elapsed, |b| b.total());
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(layer_name)
                        .font(theme::body())
                        .color(color::TEXT_STRONG)
                        .strong(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        egui::RichText::new(format_ms(total))
                            .font(theme::body())
                            .color(COLOR_GPU)
                            .strong(),
                    );
                });
            });
            if let Some(ft) = frame_total.filter(|d| !d.is_zero()) {
                ui.label(
                    egui::RichText::new(format!(
                        "{}: {} ({} / {})",
                        tr("Share of frame"),
                        pct(total, ft),
                        format_ms(total),
                        format_ms(ft),
                    ))
                    .font(theme::small())
                    .color(color::TEXT_DIM),
                );
            }

            let Some(b) = breakdown else {
                ui.separator();
                ui.label(
                    egui::RichText::new(tr("Detailed stage breakdown unavailable for this frame."))
                        .font(theme::small())
                        .color(color::TEXT_DIM),
                );
                return;
            };

            paint_stacked_bar(
                ui,
                width,
                total,
                &[
                    (b.eval, COLOR_EVAL),
                    (b.shutter_eval, COLOR_SHUTTER),
                    (b.prep, COLOR_PREP),
                    (b.render_cpu, COLOR_CPU),
                    (b.render_gpu, COLOR_GPU),
                ],
            );
            ui.add_space(2.0);

            stage_row(
                ui,
                width,
                COLOR_EVAL,
                tr("Expressions & Animation"),
                b.eval,
                total,
            );
            if !b.shutter_eval.is_zero() {
                stage_row(
                    ui,
                    width,
                    COLOR_SHUTTER,
                    tr("Motion Blur Eval"),
                    b.shutter_eval,
                    total,
                );
            }
            stage_row(
                ui,
                width,
                COLOR_PREP,
                tr("Layer & Audio Prep"),
                b.prep,
                total,
            );
            stage_row(
                ui,
                width,
                COLOR_CPU,
                tr("CPU Render & Raster"),
                b.render_cpu,
                total,
            );
            stage_row(ui, width, COLOR_GPU, tr("GPU Render"), b.render_gpu, total);

            ui.separator();
            let tip = match b.dominant_stage_key() {
                "Expressions" => tr("Bottleneck: Expressions — simplify loops or heavy noise/valueAtTime calls."),
                "Motion Blur" => tr("Bottleneck: Motion Blur — lower Samples Per Frame or disable blur on static layers."),
                "Layer Prep" => tr("Bottleneck: Layer Prep — audio waveform/spectrum window or text/shape conversion."),
                "CPU Raster" => tr("Bottleneck: CPU Raster — complex vector paths, repeaters, or CPU plugins."),
                _ => tr("Bottleneck: GPU Render — heavy blur/glow passes, high resolution, or blend stack."),
            };
            ui.label(
                egui::RichText::new(tip)
                    .font(theme::small())
                    .color(color::TEXT_DIM),
            );
        });
}

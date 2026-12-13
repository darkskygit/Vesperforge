use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use serde_json::{Value, json};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::{
    MeasuredTextRun, TextMeasurer, TextRun, TextRunLine, TypeMetrics, TypeStep, type_metrics,
    wrap_text_runs,
};
use vf_gpui::theme::{Color, ThemeMode, ThemeTokenStore};
use vf_harness_proto::view::{OpenTarget, ViewAction};

use crate::view_renderer::ViewButtonAction;

pub(super) type SessionImages<'a> = BTreeMap<&'a str, Option<[u32; 2]>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Reply {
    Node(i64),
    Run(i64, u64),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MarkdownCache {
    session: String,
    entries: HashMap<Reply, CachedReply>,
    frame: u64,
    #[cfg(test)]
    pub(super) parses: usize,
}

#[derive(Clone, Debug)]
struct CachedReply {
    frame: u64,
    key: LayoutKey,
    layout: Arc<Markdown>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LayoutKey {
    body: (usize, u64),
    streaming: bool,
    width: f32,
    text_base: f32,
    space_unit: f32,
    font_revision: u64,
    colors: [Color; 6],
    images: u64,
}

impl MarkdownCache {
    pub(super) fn begin_frame(&mut self, session: &str) {
        if self.session != session {
            self.entries.clear();
            self.session = session.to_owned();
        }
        self.frame = self.frame.wrapping_add(1);
    }

    pub(super) fn finish_frame(&mut self) {
        // Virtual row measurement visits the whole path, including replies outside the viewport.
        self.entries.retain(|_, entry| entry.frame == self.frame);
        if self.entries.capacity() > self.entries.len().saturating_mul(2) {
            self.entries.shrink_to_fit();
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn layout(
        &mut self,
        reply: Reply,
        body: &str,
        streaming: bool,
        width: f32,
        images: &SessionImages<'_>,
        style: Style<'_>,
    ) -> Arc<Markdown> {
        let geometry = style.theme.geometry();
        let key = LayoutKey {
            body: (body.len(), fingerprint(body)),
            streaming,
            width,
            text_base: geometry.text_base,
            space_unit: geometry.space_unit,
            font_revision: style.measurer.measurement_revision(),
            colors: ["ink", "ink-3", "well", "accent", "ok", "warn"]
                .map(|token| style.color(token)),
            images: if body.contains("![") {
                fingerprint(images)
            } else {
                0
            },
        };
        if let Some(entry) = self.entries.get_mut(&reply)
            && entry.key == key
        {
            entry.frame = self.frame;
            return Arc::clone(&entry.layout);
        }
        let layout = Arc::new(runs(body, streaming, width, images, style));
        #[cfg(test)]
        {
            self.parses += 1;
        }
        self.entries.insert(
            reply,
            CachedReply {
                frame: self.frame,
                key,
                layout: Arc::clone(&layout),
            },
        );
        layout
    }
}

fn fingerprint(value: &(impl Hash + ?Sized)) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[derive(Debug)]
pub(super) struct Markdown {
    pub(super) height: f32,
    elements: Vec<Element>,
}

#[derive(Debug)]
enum Element {
    Line {
        x: f32,
        y: f32,
        width: f32,
        line: Line,
    },
    Plain {
        y: f32,
        width: f32,
        line: Line,
    },
    Caret(Rect),
    Divider(Rect),
    Code {
        rect: Rect,
        text: Box<str>,
    },
    Rule {
        x: f32,
        y: f32,
        end_x: f32,
        end_y: f32,
    },
    Image {
        rect: Rect,
        hash: Box<str>,
    },
}

#[derive(Debug)]
struct Span {
    text: Box<str>,
    metrics: TypeMetrics,
    weight: FontWeight,
    color: Color,
    background: Option<Color>,
    width: f32,
    link: Option<Arc<str>>,
}

impl Span {
    fn run(&self) -> TextRun<'_> {
        TextRun {
            text: &self.text,
            metrics: self.metrics,
            weight: self.weight,
            color: self.color,
            background: self.background,
        }
    }
}

#[derive(Debug)]
struct Line {
    runs: Vec<Span>,
    height: f32,
    baseline: f32,
}

impl From<TextRunLine<'_>> for Line {
    fn from(line: TextRunLine<'_>) -> Self {
        Self::with_links(line, &[])
    }
}

struct InlineLink {
    label: Range<usize>,
    target: Arc<str>,
}

struct Inline<'a> {
    runs: Vec<TextRun<'a>>,
    links: Vec<InlineLink>,
}

impl Line {
    fn with_links(line: TextRunLine<'_>, links: &[InlineLink]) -> Self {
        Self {
            height: line.height,
            baseline: line.baseline,
            runs: line
                .runs
                .into_iter()
                .map(|span| {
                    // Line fragments borrow their source runs. Wrapped prose and table links test this
                    // so a line breaker that copies text cannot silently drop their hit regions.
                    let start = span.run.text.as_ptr() as usize;
                    let link = links
                        .get(links.partition_point(|link| link.label.end <= start))
                        .filter(|link| link.label.contains(&start))
                        .map(|link| Arc::clone(&link.target));
                    Span {
                        text: span.run.text.into(),
                        metrics: span.run.metrics,
                        weight: span.run.weight,
                        color: span.run.color,
                        background: span.run.background,
                        width: span.width,
                        link,
                    }
                })
                .collect(),
        }
    }

    fn hit_links(
        &self,
        mut x: f32,
        y: f32,
        actions: &mut Vec<ViewButtonAction>,
        scene: &mut SceneBuilder,
    ) {
        for span in &self.runs {
            if let Some(target) = &span.link {
                let index = actions.len();
                actions.push(ViewButtonAction {
                    instance_id: "transcript:link".to_owned(),
                    action: ViewAction::Open {
                        target_kind: OpenTarget::Url,
                        target_expr: "$doc.url".to_owned(),
                    },
                    doc: json!({ "url": target.as_ref() }),
                    local: Value::Null,
                    item: None,
                });
                crate::ui::hit(
                    scene,
                    Rect::new(x, y, span.width, self.height),
                    "view:button",
                    index.to_string(),
                );
            }
            x += span.width;
        }
    }

    fn paint(&self, x: f32, y: f32, scene: &mut SceneBuilder) {
        scene.text_run_line(
            x,
            y,
            &TextRunLine {
                runs: self
                    .runs
                    .iter()
                    .map(|span| MeasuredTextRun {
                        run: span.run(),
                        width: span.width,
                    })
                    .collect(),
                height: self.height,
                baseline: self.baseline,
            },
        );
    }
}

#[derive(Clone, Copy)]
pub(super) struct Style<'a> {
    pub(super) theme: &'a ThemeTokenStore,
    pub(super) mode: ThemeMode,
    pub(super) measurer: &'a dyn TextMeasurer,
}

impl Style<'_> {
    fn metrics(self, step: TypeStep) -> TypeMetrics {
        type_metrics(self.theme.geometry().text_base, step)
    }

    fn color(self, token: &str) -> Color {
        self.theme.color(self.mode, token)
    }

    fn text<'a>(self, text: &'a str, step: TypeStep, weight: FontWeight) -> TextRun<'a> {
        TextRun {
            text,
            metrics: self.metrics(step),
            weight,
            color: self.color("ink"),
            background: None,
        }
    }
}

pub(super) fn runs(
    body: &str,
    streaming: bool,
    width: f32,
    images: &SessionImages<'_>,
    style: Style<'_>,
) -> Markdown {
    let u = style.theme.geometry().space_unit;
    let mut layout = Markdown {
        height: 0.0,
        elements: Vec::new(),
    };
    let mut lines = body.split_inclusive('\n').peekable();
    let mut offset = 0;
    let mut flow = None;
    let mut gap = false;
    while let Some(raw) = lines.next() {
        offset += raw.len();
        let line = raw.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() {
            gap = true;
            flow = None;
            continue;
        }
        let trimmed = line.trim();
        let table = lines.peek().and_then(|next| table_header(line, next));
        let fence = opening_fence(line);
        let heading = heading(line);
        let divider = thematic_break(trimmed);
        let item = list_item(line);
        let image = image_ref(trimmed);
        let next_flow = if table.is_some()
            || fence.is_some()
            || heading.is_some()
            || image.is_some()
            || divider
        {
            None
        } else {
            Some(item.is_some())
        };
        if layout.height > 0.0 && (gap || next_flow.is_none() || next_flow != flow) {
            layout.height += 2.0 * u;
        }
        gap = false;
        flow = next_flow;
        let y = layout.height;
        if let Some((delimiter, language)) = fence {
            let start = offset;
            let mut end = start;
            for raw in lines.by_ref() {
                offset += raw.len();
                if raw.trim().starts_with(delimiter)
                    && raw
                        .trim()
                        .trim_start_matches(delimiter.as_bytes()[0] as char)
                        .is_empty()
                {
                    break;
                }
                end += raw.len();
            }
            layout.code(&body[start..end], language, width, style);
        } else if let Some((header, alignment)) = table {
            offset += lines.next().expect("table separator").len();
            let mut rows = vec![header];
            while let Some(cells) = lines.peek().and_then(|raw| table_cells(raw)) {
                rows.push(cells);
                offset += lines.next().expect("table row").len();
            }
            layout.table(rows, &alignment, width, style);
        } else if divider {
            layout
                .elements
                .push(Element::Divider(Rect::new(0.0, y, width, 1.0)));
            layout.height += 1.0;
        } else if let Some((level, text)) = heading {
            let step = match level {
                1 => TypeStep::Xl,
                2 => TypeStep::Lg,
                _ => TypeStep::Body,
            };
            layout.height += layout.inline_line(
                &inline(text, step, FontWeight::Semibold, style),
                0.0,
                y,
                width,
                style,
            );
        } else if let Some((indent, marker, text)) = item {
            let x = (indent as f32 * u).min(width * 0.35);
            let marker = style.text(marker, TypeStep::Body, FontWeight::Regular);
            let advance = style
                .measurer
                .measure_width(marker.text, marker.metrics.size, false)
                + 2.0 * u;
            layout.line(&[marker], x, y, advance, style);
            let x = x + advance;
            layout.height += layout.inline_line(
                &inline(text, TypeStep::Body, FontWeight::Regular, style),
                x,
                y,
                width - x,
                style,
            );
        } else if let Some((alt, target)) = image {
            if let Some((hash, size)) = target
                .strip_prefix("blob:")
                .and_then(|hash| images.get_key_value(hash))
            {
                let (w, h) = thumbnail_size(width, *size);
                let rect = Rect::new(0.0, y, w, h);
                layout.elements.push(Element::Image {
                    rect,
                    hash: (*hash).into(),
                });
                layout.height += rect.h;
            } else {
                layout.height += layout.inline_line(
                    &inline(alt, TypeStep::Body, FontWeight::Regular, style),
                    0.0,
                    y,
                    width,
                    style,
                );
            }
        } else {
            let content = inline(line, TypeStep::Body, FontWeight::Regular, style);
            if content.runs.len() == 1 && content.runs[0].text == line {
                for line in wrap_text_runs(style.measurer, &content.runs, width) {
                    layout.height += line.height;
                    layout.elements.push(Element::Plain {
                        y: layout.height - line.height,
                        width,
                        line: line.into(),
                    });
                }
            } else {
                layout.height += layout.inline_line(&content, 0.0, y, width, style);
            }
        }
    }

    if layout.height == 0.0 {
        layout.height = style.metrics(TypeStep::Body).line_height;
    }
    if streaming {
        let body = style.metrics(TypeStep::Body);
        let body_width = style.measurer.measure_width("0", body.size, false);
        let body_top = (layout.height - (body.line_height + body.size) * 0.5).max(0.0);
        let mut caret = Rect::new(0.0, body_top, body_width, body.size);
        for element in layout.elements.iter().rev() {
            let (x, y, line) = match element {
                Element::Line { x, y, line, .. } => (*x, *y, line),
                Element::Plain { y, line, .. } => (0.0, *y, line),
                Element::Rule { .. } => continue,
                Element::Image { rect, .. } => {
                    caret.x = rect.x + rect.w + 1.0;
                    break;
                }
                Element::Divider(rect) => {
                    let next_line = rect.y + rect.h;
                    caret.y = next_line + (body.line_height - body.size) * 0.5;
                    layout.height = next_line + body.line_height;
                    break;
                }
                _ => break,
            };
            if let Some(span) = line.runs.last() {
                let end = x + line.runs.iter().map(|run| run.width).sum::<f32>();
                caret = Rect::new(
                    end + 1.0,
                    y + line.baseline - span.metrics.size * 0.8,
                    style.measurer.measure_weighted(
                        "0",
                        span.metrics.size,
                        span.metrics.mono,
                        span.weight,
                    ),
                    span.metrics.size,
                );
            } else {
                caret.x = x;
                caret.y = y + (line.height - body.size).max(0.0) * 0.5;
            }
            break;
        }
        layout.elements.push(Element::Caret(caret));
    }
    layout
}

impl Markdown {
    fn inline_line(
        &mut self,
        content: &Inline<'_>,
        x: f32,
        y: f32,
        width: f32,
        style: Style<'_>,
    ) -> f32 {
        self.lay_out_line(&content.runs, &content.links, x, y, width, style)
    }

    fn line(&mut self, runs: &[TextRun<'_>], x: f32, y: f32, width: f32, style: Style<'_>) -> f32 {
        self.lay_out_line(runs, &[], x, y, width, style)
    }

    fn lay_out_line(
        &mut self,
        runs: &[TextRun<'_>],
        links: &[InlineLink],
        x: f32,
        mut y: f32,
        width: f32,
        style: Style<'_>,
    ) -> f32 {
        let start = y;
        for line in wrap_text_runs(style.measurer, runs, width) {
            let height = line.height;
            self.elements.push(Element::Line {
                x,
                y,
                width,
                line: Line::with_links(line, links),
            });
            y += height;
        }
        y - start
    }

    fn code(&mut self, text: &str, language: &str, width: f32, style: Style<'_>) {
        let u = style.theme.geometry().space_unit;
        let top = self.height;
        let header = style.metrics(TypeStep::Sm).line_height.max(16.0) + 3.0 * u;
        let pad = 3.0 * u;
        let index = self.elements.len();
        self.elements.push(Element::Code {
            rect: Rect::new(0.0, top, width, 0.0),
            text: text.into(),
        });
        if !language.is_empty() {
            let mut label = style.text(language, TypeStep::Sm, FontWeight::Medium);
            label.color = style.color("ink-3");
            let line = wrap_text_runs(style.measurer, &[label], f32::INFINITY).remove(0);
            self.elements.push(Element::Line {
                x: pad,
                y: top + u,
                width: width - 2.0 * pad - 28.0,
                line: line.into(),
            });
        }
        let mut y = top + header;
        for line in text.strip_suffix('\n').unwrap_or(text).split('\n') {
            y += self.line(
                &code_runs(line.trim_end_matches('\r'), style),
                pad,
                y,
                width - 2.0 * pad,
                style,
            );
        }
        self.height = y + 2.0 * u;
        let Element::Code { rect, .. } = &mut self.elements[index] else {
            unreachable!("code block");
        };
        rect.h = self.height - top;
    }

    fn table(&mut self, rows: Vec<Vec<&str>>, alignment: &[Align], width: f32, style: Style<'_>) {
        let u = style.theme.geometry().space_unit;
        let pad = (2.0 * u).min(width / (alignment.len() as f32 * 4.0));
        let mut natural = vec![0.0_f32; alignment.len()];
        let mut minimum = natural.clone();
        let rows: Vec<Vec<_>> = rows
            .into_iter()
            .enumerate()
            .map(|(i, cells)| {
                (0..alignment.len())
                    .map(|j| {
                        let weight = if i == 0 {
                            FontWeight::Semibold
                        } else {
                            FontWeight::Regular
                        };
                        let runs = inline(
                            cells.get(j).copied().unwrap_or_default(),
                            TypeStep::Body,
                            weight,
                            style,
                        );
                        let (full, word) = intrinsic_widths(&runs.runs, style.measurer);
                        natural[j] = natural[j].max(full);
                        minimum[j] = minimum[j].max(word);
                        runs
                    })
                    .collect()
            })
            .collect();
        let available = (width - 2.0 * pad * alignment.len() as f32).max(0.0);
        let widths = column_widths(&natural, &minimum, available);
        let table_w = widths.iter().sum::<f32>() + 2.0 * pad * widths.len() as f32;
        let top = self.height;
        let mut y = top;
        for row in rows {
            let mut x = 0.0;
            let mut bottom = y;
            for ((content, width), align) in row.into_iter().zip(&widths).zip(alignment) {
                let mut line_y = y + u;
                for line in wrap_text_runs(style.measurer, &content.runs, *width) {
                    let advance = line.runs.iter().map(|run| run.width).sum::<f32>();
                    let extra = (*width - advance).max(0.0);
                    let align_x = match align {
                        Align::Left => 0.0,
                        Align::Center => extra * 0.5,
                        Align::Right => extra,
                    };
                    let height = line.height;
                    self.elements.push(Element::Line {
                        x: x + pad + align_x,
                        y: line_y,
                        width: *width - align_x,
                        line: Line::with_links(line, &content.links),
                    });
                    line_y += height;
                }
                bottom = bottom.max(line_y);
                x += width + 2.0 * pad;
            }
            self.elements.push(Element::Rule {
                x: 0.0,
                y,
                end_x: table_w,
                end_y: y,
            });
            y = bottom + u;
        }
        self.elements.push(Element::Rule {
            x: 0.0,
            y,
            end_x: table_w,
            end_y: y,
        });
        let mut x = 0.0;
        for w in widths {
            self.elements.push(Element::Rule {
                x,
                y: top,
                end_x: x,
                end_y: y,
            });
            x += w + 2.0 * pad;
        }
        self.elements.push(Element::Rule {
            x: table_w,
            y: top,
            end_x: table_w,
            end_y: y,
        });
        self.height = y;
    }

    pub(super) fn paint(
        &self,
        bounds: Rect,
        style: Style<'_>,
        actions: Option<&mut Vec<ViewButtonAction>>,
        scene: &mut SceneBuilder,
    ) {
        let mut actions = actions;
        let geom = style.theme.geometry();
        for element in &self.elements {
            match element {
                Element::Line { x, y, width, line } => {
                    let x = bounds.x + x;
                    let y = bounds.y + y;
                    let clipped =
                        line.runs.iter().map(|run| run.width).sum::<f32>() > *width + 0.01;
                    if clipped {
                        scene.push_clip(Rect::new(x, y, width.max(0.0), line.height));
                    }
                    line.paint(x, y, scene);
                    if let Some(actions) = actions.as_deref_mut() {
                        line.hit_links(x, y, actions, scene);
                    }
                    if clipped {
                        scene.pop_clip();
                    }
                }
                Element::Plain { y, width, line } => {
                    if let Some(span) = line.runs.first() {
                        let run = span.run();
                        scene.text(
                            bounds.x,
                            bounds.y + y,
                            run.text,
                            run.color,
                            run.metrics.size,
                            run.metrics.line_height,
                            false,
                            run.weight,
                            false,
                            Some(*width),
                        );
                    }
                }
                Element::Caret(rect) | Element::Divider(rect) => {
                    let color = if matches!(element, Element::Caret(_)) {
                        "ink"
                    } else {
                        "sep"
                    };
                    scene.fill_rect(
                        Rect::new(bounds.x + rect.x, bounds.y + rect.y, rect.w, rect.h),
                        style.color(color),
                        0.0,
                    );
                }
                Element::Code { rect, text } => {
                    let rect = Rect::new(rect.x + bounds.x, rect.y + bounds.y, rect.w, rect.h);
                    scene.fill_rect(rect, style.color("well"), geom.radius_block);
                    if let Some(actions) =
                        actions.as_deref_mut().filter(|_| !text.trim().is_empty())
                    {
                        let hit = Rect::new(rect.x + rect.w - 28.0, rect.y, 28.0, 28.0);
                        scene.icon(
                            IconId::Copy,
                            Rect::new(hit.x + 6.0, hit.y + 6.0, 16.0, 16.0),
                            style.color("ink-3"),
                            ICON_STROKE,
                        );
                        let index = actions.len();
                        actions.push(ViewButtonAction {
                            instance_id: "transcript".to_owned(),
                            action: ViewAction::Copy {
                                text_expr: "$doc.code".to_owned(),
                            },
                            doc: json!({"code": text}),
                            local: Value::Null,
                            item: None,
                        });
                        crate::ui::hit(scene, hit, "view:button", index.to_string());
                    }
                }
                Element::Rule { x, y, end_x, end_y } => scene.line(
                    bounds.x + x,
                    bounds.y + y,
                    bounds.x + end_x,
                    bounds.y + end_y,
                    style.color("sep"),
                    1.0,
                ),
                Element::Image { rect, hash } => {
                    let rect = Rect::new(rect.x + bounds.x, rect.y + bounds.y, rect.w, rect.h);
                    scene.image(hash, rect);
                }
            }
        }
    }
}

fn thematic_break(line: &str) -> bool {
    let mut marks = line.bytes().filter(|byte| !byte.is_ascii_whitespace());
    let Some(marker @ (b'-' | b'*' | b'_')) = marks.next() else {
        return false;
    };
    marks.next() == Some(marker) && marks.next() == Some(marker) && marks.all(|ch| ch == marker)
}

fn heading(line: &str) -> Option<(usize, &str)> {
    let n = line.bytes().take_while(|&byte| byte == b'#').count();
    (1..=6).contains(&n).then_some(())?;
    Some((n, line[n..].strip_prefix(' ')?))
}

fn opening_fence(line: &str) -> Option<(&str, &str)> {
    let line = line.trim_start();
    let ch = line.as_bytes().first().copied()?;
    if !matches!(ch, b'`' | b'~') {
        return None;
    }
    let count = line.bytes().take_while(|&byte| byte == ch).count();
    (count >= 3).then(|| (&line[..count], line[count..].trim()))
}

fn list_item(line: &str) -> Option<(usize, &str, &str)> {
    let text = line.trim_start_matches([' ', '\t']);
    let indent = line[..line.len() - text.len()]
        .bytes()
        .map(|byte| if byte == b'\t' { 4 } else { 1 })
        .sum();
    let (marker, body) = text.split_once(' ')?;
    if matches!(marker, "-" | "+" | "*") {
        return Some((indent, "•", body.trim_start()));
    }
    let number = marker.strip_suffix(['.', ')'])?;
    (!number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())).then_some((
        indent,
        marker,
        body.trim_start(),
    ))
}

fn thumbnail_size(column_width: f32, size: Option<[u32; 2]>) -> (f32, f32) {
    let max_width = column_width.min(240.0);
    // Keep portrait thumbnails within the transcript's 240 px image height.
    let max_height: f32 = 240.0;
    let Some([width, height]) = size else {
        return (max_width, max_width * 0.5625);
    };
    let (width, height) = (width as f32, height as f32);
    let scale = (max_width / width).min(max_height / height).min(1.0);
    (width * scale, height * scale)
}

fn image_ref(line: &str) -> Option<(&str, &str)> {
    let (alt, target) = line.strip_prefix("![")?.split_once("](")?;
    let target = target.strip_suffix(')')?;
    (!target.contains(['(', ')'])).then_some((alt, target))
}

#[derive(Clone, Copy)]
enum Align {
    Left,
    Center,
    Right,
}

fn table_cells(line: &str) -> Option<Vec<&str>> {
    let line = line.trim();
    let mut breaks = Vec::new();
    let mut escaped = false;
    for (index, ch) in line.char_indices() {
        if !escaped && ch == '|' {
            breaks.push(index);
        }
        escaped = !escaped && ch == '\\';
    }
    if breaks.is_empty() {
        return None;
    }
    let mut cells = Vec::with_capacity(breaks.len() + 1);
    let mut start = 0;
    for index in breaks {
        if index > 0 {
            cells.push(line[start..index].trim());
        }
        start = index + 1;
    }
    if start < line.len() {
        cells.push(line[start..].trim());
    }
    (!cells.is_empty()).then_some(cells)
}

fn table_header<'a>(header: &'a str, separator: &str) -> Option<(Vec<&'a str>, Vec<Align>)> {
    let header = table_cells(header)?;
    let sep = table_cells(separator)?;
    if header.len() != sep.len() {
        return None;
    }
    let alignment = sep
        .into_iter()
        .map(|cell| {
            let dashes = cell.trim_matches(':');
            if dashes.is_empty() || !dashes.bytes().all(|ch| ch == b'-') {
                return None;
            }
            Some(match (cell.starts_with(':'), cell.ends_with(':')) {
                (true, true) => Align::Center,
                (_, true) => Align::Right,
                _ => Align::Left,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some((header, alignment))
}

fn intrinsic_widths(runs: &[TextRun<'_>], measurer: &dyn TextMeasurer) -> (f32, f32) {
    let width = |runs: &[TextRun<'_>]| {
        wrap_text_runs(measurer, runs, f32::INFINITY)
            .iter()
            .flat_map(|line| &line.runs)
            .map(|span| span.width)
            .sum::<f32>()
    };
    let natural = width(runs);
    let mut longest = 0.0_f32;
    let mut word = Vec::new();
    for run in runs {
        for part in run.text.split_inclusive(' ') {
            word.push(TextRun {
                text: part.trim_end_matches(' '),
                ..*run
            });
            if part.ends_with(' ') {
                longest = longest.max(width(&word));
                word.clear();
            }
        }
    }
    (natural, longest.max(width(&word)))
}

fn column_widths(natural: &[f32], minimum: &[f32], available: f32) -> Vec<f32> {
    let full = natural.iter().sum::<f32>();
    let floor = minimum.iter().sum::<f32>();
    if full <= available {
        natural.to_vec()
    } else if floor >= available {
        // The shared line breaker falls back to character breaks when a word cannot fit.
        minimum.iter().map(|w| (w * available) / floor).collect()
    } else {
        let keep = (available - floor) / (full - floor);
        natural
            .iter()
            .zip(minimum)
            .map(|(w, min)| min + (w - min) * keep)
            .collect()
    }
}

fn inline<'a>(text: &'a str, step: TypeStep, weight: FontWeight, style: Style<'_>) -> Inline<'a> {
    let plain = |text| style.text(text, step, weight);
    let mut runs = Vec::new();
    let mut links = Vec::new();
    let mut start = 0;
    let mut scan = 0;
    while let Some(index) = text[scan..].find(['`', '*', '_', '\\', '[']) {
        let open = scan + index;
        let tail = &text[open..];
        let ch = tail.as_bytes()[0];
        let len = tail.bytes().take_while(|&byte| byte == ch).count();
        scan = open + len;
        if ch == b'\\' && tail.as_bytes().get(1).is_some_and(u8::is_ascii_punctuation) {
            runs.push(plain(&text[start..open]));
            runs.push(plain(&tail[1..2]));
            start = open + 2;
            scan = start;
            continue;
        }
        if ch == b'[' {
            if let Some((label, target, len)) = link_ref(tail) {
                scan = open + len;
                if !text[..open].ends_with('!') {
                    runs.push(plain(&text[start..open]));
                    if web_link(target) {
                        runs.push(TextRun {
                            color: style.color("accent"),
                            ..plain(label)
                        });
                        let label_start = label.as_ptr() as usize;
                        links.push(InlineLink {
                            label: label_start..label_start + label.len(),
                            target: target.into(),
                        });
                    } else {
                        runs.push(plain(label));
                    }
                    start = scan;
                }
            }
            continue;
        }
        if ch == b'_' && text[..open].ends_with(char::is_alphanumeric) {
            continue;
        }
        let delimiter = &tail[..len];
        let content = &tail[len..];
        let close = (ch == b'`' || len <= 3 && ch != b'\\')
            .then(|| find_closing(content, delimiter))
            .flatten();
        let Some(close) = close else {
            // Keep unmatched delimiters literal until a closing delimiter arrives.
            continue;
        };
        runs.push(plain(&text[start..open]));
        let value = &content[..close];
        runs.push(if ch == b'`' {
            let code = style.metrics(TypeStep::Code);
            TextRun {
                metrics: TypeMetrics {
                    line_height: style.metrics(step).line_height,
                    ..code
                },
                background: Some(style.color("well")),
                ..plain(value)
            }
        } else {
            let emphasis = if len > 1 {
                FontWeight::Semibold
            } else {
                FontWeight::Medium
            };
            style.text(value, step, emphasis)
        });
        start = scan + close + len;
        scan = start;
    }
    runs.push(plain(&text[start..]));
    Inline { runs, links }
}

fn link_ref(tail: &str) -> Option<(&str, &str, usize)> {
    let label_start = &tail[1..];
    let close = label_start.find(['[', ']'])?;
    let rest = label_start[close..].strip_prefix("](")?;
    let label = &label_start[..close];
    if label.is_empty() {
        return None;
    }
    let mut depth = 0;
    let end = rest.bytes().enumerate().find_map(|(index, byte)| {
        match byte {
            b'(' => depth += 1,
            b')' if depth == 0 => return Some(index),
            b')' => depth -= 1,
            _ => {}
        }
        None
    })?;
    Some((label, &rest[..end], tail.len() - rest.len() + end + 1))
}

fn web_link(target: &str) -> bool {
    if target.contains(|ch: char| ch.is_whitespace() || ch.is_control() || ch == '\\') {
        return false;
    }
    let Some((scheme, rest)) = target.split_once("://") else {
        return false;
    };
    (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
        && !rest.is_empty()
        && !rest.starts_with(['/', '?', '#'])
}

fn find_closing(content: &str, delimiter: &str) -> Option<usize> {
    if !delimiter.starts_with('`') && content.starts_with(char::is_whitespace) {
        return None;
    }
    let ch = delimiter.as_bytes()[0];
    content.match_indices(delimiter).find_map(|(index, _)| {
        let before = &content[..index];
        let after = content.as_bytes().get(index + delimiter.len());
        let valid = !before.is_empty()
            && (ch == b'`' || !before.ends_with('\\'))
            && before.as_bytes().last() != Some(&ch)
            && after != Some(&ch)
            && (ch == b'`' || !before.ends_with(char::is_whitespace))
            && (ch != b'_'
                || !content[index + delimiter.len()..].starts_with(char::is_alphanumeric));
        valid.then_some(index)
    })
}

fn code_runs<'a>(text: &'a str, style: Style<'_>) -> Vec<TextRun<'a>> {
    let mut runs = Vec::new();
    let mut rest = text;
    while let Some(ch) = rest.chars().next() {
        let (end, tone) = if rest.starts_with("//") {
            (rest.len(), "ink-3")
        } else if matches!(ch, '"' | '\'') {
            let mut escaped = false;
            let end = rest[ch.len_utf8()..].char_indices().find_map(|(i, c)| {
                let closed = !escaped && c == ch;
                escaped = !escaped && c == '\\';
                closed.then_some(i + 2 * ch.len_utf8())
            });
            (end.unwrap_or(rest.len()), "ok")
        } else if ch.is_alphanumeric() || ch == '_' {
            let end = rest
                .find(|c: char| !c.is_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            let tone = match &rest[..end] {
                "as" | "async" | "await" | "break" | "class" | "const" | "def" | "else"
                | "enum" | "export" | "false" | "fn" | "for" | "from" | "func" | "function"
                | "if" | "impl" | "import" | "in" | "let" | "match" | "mut" | "null" | "pub"
                | "return" | "struct" | "true" | "type" | "use" | "var" | "while" => "accent",
                _ if ch.is_ascii_digit() => "warn",
                _ => "ink",
            };
            (end, tone)
        } else {
            (ch.len_utf8(), "ink")
        };
        let (token, remaining) = rest.split_at(end);
        runs.push(TextRun {
            color: style.color(tone),
            ..style.text(token, TypeStep::Code, FontWeight::Regular)
        });
        rest = remaining;
    }
    if runs.is_empty() {
        runs.push(style.text("", TypeStep::Code, FontWeight::Regular));
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use vf_gpui::text::CachedTextMeasurer;

    #[test]
    fn markdown_reserves_the_intrinsic_thumbnail_box() {
        use vf_gpui::scene::DrawCommand;

        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let style = Style {
            theme: &theme,
            mode: ThemeMode::Light,
            measurer: &measurer,
        };
        let hash = "a".repeat(64);
        let body = format!("![Attachment](blob:{hash})");
        let mut cache = MarkdownCache::default();
        let cases = [
            (360.0, None, (240.0, 135.0)),
            (360.0, Some([480, 240]), (240.0, 120.0)),
            (360.0, Some([120, 480]), (60.0, 240.0)),
            (360.0, Some([96, 60]), (96.0, 60.0)),
            (100.0, Some([480, 240]), (100.0, 50.0)),
        ];
        for (index, (width, size, (w, h))) in cases.into_iter().enumerate() {
            cache.begin_frame("fixture");
            let images = BTreeMap::from([(hash.as_str(), size)]);
            let layout = cache.layout(Reply::Node(1), &body, false, width, &images, style);
            assert_eq!(cache.parses, index + 1);
            assert_eq!(layout.height, h);
            let mut scene = SceneBuilder::new(width, 400.0, 2.0);
            layout.paint(
                Rect::new(0.0, 0.0, width, layout.height),
                style,
                None,
                &mut scene,
            );
            assert!(matches!(scene.finish().commands.as_slice(),
                [DrawCommand::Image { hash: image, rect }] if *image == hash && *rect == Rect::new(0.0, 0.0, w, h)));
            cache.finish_frame();
        }
    }

    #[test]
    fn markdown_web_links_wrap_and_use_the_visible_run_for_hits() {
        use vf_gpui::input::CursorKind;
        use vf_gpui::scene::DrawCommand;

        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let mode = ThemeMode::Light;
        let style = Style {
            theme: &theme,
            mode,
            measurer: &measurer,
        };
        let body = "[Read the full deployment runbook and follow-up checklist](https://example.com/a(b))\n\n\
                    [HTTP](HTTP://example.com)\n\n\
                    [Relative](/project) [Email](mailto:demo@example.com)\n\n\
                    [Script](javascript:alert(1)) [Empty](https:///example.com)\n\n\
                    https://example.com/bare\n\n\
                    | Notes | Link |\n| --- | --- |\n| Test | [Docs portal with staging checklist and rollback steps](https://example.com/docs) |";
        let layout = runs(body, false, 240.0, &BTreeMap::new(), style);
        let mut scene = SceneBuilder::new(260.0, 1000.0, 2.0);
        let mut actions = Vec::new();
        layout.paint(
            Rect::new(10.0, 0.0, 240.0, layout.height),
            style,
            Some(&mut actions),
            &mut scene,
        );
        let frame = scene.finish();
        let accent = style.color("accent").to_css();
        let links: Vec<_> = frame
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                DrawCommand::TextRun {
                    x,
                    baseline,
                    text,
                    color,
                    ..
                } if *color == accent => Some((*x, *baseline, text.as_str())),
                _ => None,
            })
            .collect();
        assert!(
            links
                .iter()
                .any(|(_, _, text)| text.starts_with("Docs portal"))
        );
        assert!(links.iter().any(|(_, _, text)| *text == "HTTP"));
        assert_eq!(links.len(), actions.len());
        assert_eq!(links.len(), frame.hit_regions.len());
        for target in ["https://example.com/a(b)", "https://example.com/docs"] {
            let wrapped = actions
                .iter()
                .filter(|action| action.doc["url"] == target)
                .count();
            assert!(wrapped > 1, "{target} must retain its action across wraps");
        }
        for ((x, baseline, _), (hit, action)) in
            links.iter().zip(frame.hit_regions.iter().zip(&actions))
        {
            assert_eq!(hit.cursor, CursorKind::Pointer);
            assert_eq!(hit.rect.x, *x);
            assert!(hit.rect.y <= *baseline && *baseline < hit.rect.y + hit.rect.h);
            assert!(hit.rect.x + hit.rect.w <= 250.0);
            assert!(matches!(
                action.action,
                ViewAction::Open {
                    target_kind: OpenTarget::Url,
                    ..
                }
            ));
            assert!(web_link(action.doc["url"].as_str().expect("URL string")));
        }
        let ink = style.color("ink").to_css();
        let text_runs: Vec<_> = frame
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                DrawCommand::Text { text, color, .. }
                | DrawCommand::TextRun { text, color, .. } => Some((text.as_str(), color.as_str())),
                _ => None,
            })
            .collect();
        for (label, target, color, actionable) in [
            ("HTTP", "HTTP://example.com", accent.as_str(), true),
            ("Email", "mailto:demo@example.com", ink.as_str(), false),
            ("Relative", "/project", ink.as_str(), false),
            ("Script", "javascript:alert(1)", ink.as_str(), false),
            ("Empty", "https:///example.com", ink.as_str(), false),
        ] {
            assert!(text_runs.contains(&(label, color)), "{label}");
            assert!(
                !text_runs.iter().any(|(text, _)| text.contains(target)),
                "{target}"
            );
            assert_eq!(
                actions.iter().any(|act| act.doc["url"] == target),
                actionable,
                "{label}"
            );
        }
        assert!(text_runs.contains(&("https://example.com/bare", ink.as_str())));
    }

    #[test]
    fn markdown_dividers_and_streaming_caret_use_the_documented_geometry() {
        use vf_gpui::scene::DrawCommand;

        let theme = ThemeTokenStore::from_embedded();
        let measurer = CachedTextMeasurer::new();
        let mode = ThemeMode::Dark;
        let style = Style {
            theme: &theme,
            mode,
            measurer: &measurer,
        };
        let images = BTreeMap::new();
        let u = theme.geometry().space_unit;
        let prose = style.metrics(TypeStep::Body);
        let layout = runs(
            "Before\n---\nAfter\n\n***\n\n___\n\n| Head | Info |\n| --- | --- |\n| Code | End |\n\n```\n---\n```",
            false,
            360.0,
            &images,
            style,
        );
        let mut scene = SceneBuilder::new(360.0, 800.0, 2.0);
        layout.paint(
            Rect::new(0.0, 0.0, 360.0, layout.height),
            style,
            None,
            &mut scene,
        );
        let frame = scene.finish();
        let sep = style.color("sep").to_css();
        let rules: Vec<_> = frame
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                DrawCommand::FillRect { rect, color, .. } if *color == sep => Some(*rect),
                _ => None,
            })
            .collect();
        assert_eq!(
            rules.len(),
            3,
            "A table delimiter and a fenced line do not make thematic breaks"
        );
        assert_eq!(
            rules[0],
            Rect::new(0.0, prose.line_height + 2.0 * u, 360.0, 1.0)
        );
        assert!(
            frame
                .commands
                .iter()
                .any(|cmd| matches!(cmd, DrawCommand::Text { text, y, .. }
            if text == "After" && *y == rules[0].y + 1.0 + 2.0 * u))
        );

        let body = "Using `code`";
        let settled = runs(body, false, 360.0, &images, style);
        let streaming = runs(body, true, 360.0, &images, style);
        let Some(Element::Caret(caret)) = streaming.elements.last() else {
            panic!("streaming block caret")
        };
        let code = style.metrics(TypeStep::Code);
        assert_eq!(caret.w, measurer.measure_width("0", code.size, true));
        assert_eq!(caret.h, code.size);
        assert_eq!(streaming.height, settled.height);

        let divider = runs("Ready\n---", false, 360.0, &images, style);
        let divider_stream = runs("Ready\n---", true, 360.0, &images, style);
        assert_eq!(divider_stream.height - divider.height, prose.line_height);

        let mut scene = SceneBuilder::new(360.0, 800.0, 2.0);
        streaming.paint(
            Rect::new(0.0, 0.0, 360.0, streaming.height),
            style,
            None,
            &mut scene,
        );
        let ink = style.color("ink").to_css();
        assert!(scene.finish().commands.iter().any(|cmd| matches!(cmd,
            DrawCommand::FillRect { rect, color, .. } if *rect == caret.snap(2.0) && *color == ink)));
    }

    #[test]
    fn markdown_cache_invalidation_and_eviction_match_a_fresh_layout() {
        let theme = ThemeTokenStore::from_embedded();
        let mut measurer = CachedTextMeasurer::new();
        let mut cache = MarkdownCache::default();
        cache.begin_frame("fixture");
        let images = BTreeMap::new();
        let body = "# Review\n\nReady with `code`.";
        let render = |layout: &Markdown, style| {
            let mut scene = SceneBuilder::new(390.0, 800.0, 1.0);
            layout.paint(
                Rect::new(0.0, 0.0, 358.0, layout.height),
                style,
                None,
                &mut scene,
            );
            scene.finish().commands
        };
        let get = |cache: &mut MarkdownCache,
                   measurer: &CachedTextMeasurer,
                   reply,
                   body,
                   streaming,
                   width| {
            cache.layout(
                reply,
                body,
                streaming,
                width,
                &images,
                Style {
                    theme: &theme,
                    mode: ThemeMode::Light,
                    measurer,
                },
            )
        };
        let reply = Reply::Node(1);
        let first = get(&mut cache, &measurer, reply, body, false, 358.0);
        let redraw = get(&mut cache, &measurer, reply, body, false, 358.0);
        assert!(Arc::ptr_eq(&first, &redraw));
        assert_eq!(cache.parses, 1);

        let glyph_width = measurer.measure_weighted("Review", 18.0, false, FontWeight::Semibold);
        measurer.insert_width("Review", 18.0, false, FontWeight::Semibold, glyph_width);
        let unchanged = get(&mut cache, &measurer, reply, body, false, 358.0);
        assert!(Arc::ptr_eq(&first, &unchanged));
        assert_eq!(cache.parses, 1);
        measurer.insert_width(
            "Review",
            18.0,
            false,
            FontWeight::Semibold,
            glyph_width + 2.0,
        );
        let corrected = get(&mut cache, &measurer, reply, body, false, 358.0);
        assert!(!Arc::ptr_eq(&first, &corrected));
        assert_eq!(cache.parses, 2);
        get(&mut cache, &measurer, reply, body, false, 359.0);
        assert_eq!(cache.parses, 3);
        let corrected = get(&mut cache, &measurer, reply, body, false, 358.0);

        let run = Reply::Run(5, 1);
        for (i, prefix) in ["#", "# Rev", "# Review", "# Review\nReady"]
            .into_iter()
            .enumerate()
        {
            let one = get(&mut cache, &measurer, run, prefix, true, 358.0);
            let two = get(&mut cache, &measurer, run, prefix, true, 358.0);
            assert!(Arc::ptr_eq(&one, &two));
            assert_eq!(cache.parses, 5 + i);
        }

        cache.finish_frame();
        cache.begin_frame("fixture");
        get(&mut cache, &measurer, run, "# Review\nReady", true, 358.0);
        cache.finish_frame();
        assert!(!cache.entries.contains_key(&reply));
        assert!(cache.entries.contains_key(&run));
        cache.begin_frame("fixture");
        let restored = get(&mut cache, &measurer, reply, body, false, 358.0);
        let style = Style {
            theme: &theme,
            mode: ThemeMode::Light,
            measurer: &measurer,
        };
        assert!(!Arc::ptr_eq(&restored, &corrected));
        assert_eq!(restored.height, corrected.height);
        assert_eq!(render(&restored, style), render(&corrected, style));
        cache.finish_frame();
        cache.begin_frame("other session");
        assert_eq!(cache.len(), 0);
    }
}

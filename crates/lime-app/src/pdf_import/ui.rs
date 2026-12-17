//! 试题 PDF/Word 导入与 Slint 弹窗 UI 状态同步适配器。

use super::{
    load_catalog_paper, load_exercise_source_progressive, pick_initial_paper_index,
    LoadedExerciseSource,
};
use lime_core::exercise_ocr::{split_ocr_papers, PdfPaperEntry};
use slint::ComponentHandle;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// PDF/试题导入后台任务向 UI 发送的事件。
pub enum PdfUiEvent {
    Progress {
        req_id: u64,
        text: String,
    },
    FileLoaded {
        req_id: u64,
        file_name: String,
        result: Result<LoadedExerciseSource, String>,
    },
    PaperLoaded {
        req_id: u64,
        idx: usize,
        result: Result<String, String>,
    },
    CatalogCompleted {
        cancel: Arc<AtomicBool>,
        pdf_path: PathBuf,
        entries: Vec<PdfPaperEntry>,
    },
}

/// 在后台线程中执行渐进式试题读取，并将进度、首套结果及后续完整目录通过 `send` 推送给 UI。
#[allow(clippy::too_many_arguments)]
pub fn load_exercise_source_for_ui(
    path: &Path,
    page_range: &str,
    listening_only: bool,
    audio_path: Option<&Path>,
    cancel: &Arc<AtomicBool>,
    req_id: u64,
    file_name: &str,
    send: impl Fn(PdfUiEvent) + Send + Sync + 'static,
) {
    let send = Arc::new(send);
    let mut initial_sent = false;
    let send_prog = Arc::clone(&send);
    let send_init = Arc::clone(&send);
    let send_done = Arc::clone(&send);
    let cancel_msg = Arc::clone(cancel);
    let file_name_init = file_name.to_string();

    let res = load_exercise_source_progressive(
        path,
        page_range,
        listening_only,
        audio_path,
        cancel,
        |msg| {
            send_prog(PdfUiEvent::Progress {
                req_id,
                text: msg.to_string(),
            });
        },
        |loaded| {
            initial_sent = true;
            send_init(PdfUiEvent::FileLoaded {
                req_id,
                file_name: file_name_init,
                result: Ok(loaded),
            });
        },
        |pdf_path, entries| {
            send_done(PdfUiEvent::CatalogCompleted {
                cancel: cancel_msg,
                pdf_path,
                entries,
            });
        },
    );

    if let Err(e) = res {
        if !initial_sent {
            send(PdfUiEvent::FileLoaded {
                req_id,
                file_name: file_name.to_string(),
                result: Err(e),
            });
        }
    }
}

/// 在后台线程中按需识别目录中指定试卷，并将进度与结果推送给 UI。
pub fn load_catalog_paper_for_ui(
    pdf_path: &Path,
    entry: &PdfPaperEntry,
    req_id: u64,
    idx: usize,
    send: impl Fn(PdfUiEvent) + Send + Sync + 'static,
) {
    let result = load_catalog_paper(pdf_path, entry, |msg| {
        send(PdfUiEvent::Progress {
            req_id,
            text: msg.to_string(),
        });
    });
    send(PdfUiEvent::PaperLoaded {
        req_id,
        idx,
        result,
    });
}

/// 统一处理后台 PDF/试题任务发回 UI 的事件。
#[allow(clippy::too_many_arguments)]
pub fn handle_pdf_ui_event(
    ui: &crate::MainWindow,
    ocr_req_gen: u64,
    audio_path: Option<&Path>,
    ocr_papers: &mut Vec<(String, String)>,
    pdf_catalog: &mut Option<(PathBuf, Vec<PdfPaperEntry>)>,
    pdf_bg_cancel: &mut Option<Arc<AtomicBool>>,
    ev: PdfUiEvent,
) {
    match ev {
        PdfUiEvent::Progress { req_id, text } if ocr_req_gen == req_id => {
            ui.set_exercise_import_notice(text.clone().into());
            ui.set_status(text.into());
        }
        PdfUiEvent::Progress { .. } => {}
        PdfUiEvent::FileLoaded {
            req_id,
            file_name,
            result,
        } if ocr_req_gen == req_id => {
            ui.set_exercise_import_loading(false);
            match result {
                Ok(loaded) => apply_loaded_exercise_source(
                    ui,
                    ocr_papers,
                    pdf_catalog,
                    audio_path,
                    &file_name,
                    loaded,
                ),
                Err(e) => {
                    ui.set_exercise_import_notice("".into());
                    ui.set_exercise_import_error(format!("读取 {file_name} 失败：{e}").into());
                    let is_pdf = file_name.to_ascii_lowercase().ends_with(".pdf");
                    ui.set_status(
                        if is_pdf {
                            "PDF 文档读取失败"
                        } else {
                            "Word 文档读取失败"
                        }
                        .into(),
                    );
                    if lime_tts::is_vc_runtime_error(&e) {
                        crate::tts_session::prompt_vc_runtime_once(&ui.as_weak());
                    }
                }
            }
        }
        PdfUiEvent::FileLoaded { .. } => {}
        PdfUiEvent::PaperLoaded {
            req_id,
            idx,
            result,
        } if ocr_req_gen == req_id => {
            ui.set_exercise_import_loading(false);
            match result {
                Ok(text) => apply_loaded_catalog_paper(ui, ocr_papers, idx, text),
                Err(e) => {
                    ui.set_exercise_import_error(format!("识别所选试卷失败：{e}").into());
                    ui.set_status("所选试卷识别失败".into());
                }
            }
        }
        PdfUiEvent::PaperLoaded { .. } => {}
        PdfUiEvent::CatalogCompleted {
            cancel,
            pdf_path,
            entries,
        } => {
            let active = pdf_bg_cancel
                .as_ref()
                .is_some_and(|c| Arc::ptr_eq(c, &cancel) && !c.load(Ordering::Relaxed));
            if active {
                *pdf_bg_cancel = None;
                apply_completed_pdf_catalog(ui, ocr_papers, pdf_catalog, pdf_path, entries);
            }
        }
    }
}

/// 将提取到的试题来源（直出文本或 PDF 目录）刷新到导入弹窗 UI。
pub fn apply_loaded_exercise_source(
    ui: &crate::MainWindow,
    ocr_papers: &mut Vec<(String, String)>,
    pdf_catalog: &mut Option<(PathBuf, Vec<PdfPaperEntry>)>,
    audio_path: Option<&Path>,
    file_name: &str,
    loaded: LoadedExerciseSource,
) {
    match loaded {
        LoadedExerciseSource::Direct { text, notice } => {
            *pdf_catalog = None;
            let papers = split_ocr_papers(&text);
            let idx = pick_initial_paper_index(&papers, audio_path);
            let names: Vec<slint::SharedString> =
                papers.iter().map(|(t, _)| t.as_str().into()).collect();
            let shown = papers
                .get(idx)
                .map(|p| p.1.as_str())
                .unwrap_or(&text)
                .to_string();
            *ocr_papers = papers;

            ui.set_exercise_ocr_papers(slint::ModelRc::new(slint::VecModel::from(names)));
            ui.set_exercise_ocr_paper_idx(idx as i32);
            ui.set_exercise_import_text(shown.into());
            ui.set_exercise_import_error("".into());
            let notice = notice.unwrap_or_default();
            let status = if notice.is_empty() {
                format!("已读取 {file_name}，请检查提取结果后导入")
            } else {
                format!("已读取 {file_name}，但未识别到听力分区，已导入全文")
            };
            ui.set_exercise_import_notice(notice.into());
            ui.set_status(status.into());
        }
        LoadedExerciseSource::PdfCatalog {
            pdf_path,
            entries,
            initial_idx,
            initial_text,
            catalog_complete,
        } => {
            let names: Vec<slint::SharedString> =
                entries.iter().map(|e| e.title.as_str().into()).collect();
            let papers: Vec<(String, String)> = entries
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    let body = if i == initial_idx {
                        initial_text.clone()
                    } else {
                        String::new()
                    };
                    (e.title.clone(), body)
                })
                .collect();
            *ocr_papers = papers;
            *pdf_catalog = Some((pdf_path, entries));

            ui.set_exercise_ocr_papers(slint::ModelRc::new(slint::VecModel::from(names)));
            ui.set_exercise_ocr_paper_idx(initial_idx as i32);
            ui.set_exercise_import_text(initial_text.into());
            ui.set_exercise_import_error("".into());
            let notice = if catalog_complete {
                "已识别 PDF 试卷目录并预加载匹配试卷；点击列表其它试卷将按需识别。"
            } else {
                "已优先识别匹配试卷，正在后台补全其余 PDF 目录…"
            };
            ui.set_exercise_import_notice(notice.into());
            ui.set_status(format!("已读取 {file_name} 目录，请核对或切换试卷").into());
        }
    }
}

/// 后台完整 PDF 目录扫描完成后，刷新下拉目录并保留已识别试卷内容与当前选中项。
pub fn apply_completed_pdf_catalog(
    ui: &crate::MainWindow,
    ocr_papers: &mut Vec<(String, String)>,
    pdf_catalog: &mut Option<(PathBuf, Vec<PdfPaperEntry>)>,
    pdf_path: PathBuf,
    entries: Vec<PdfPaperEntry>,
) {
    let Some((cur_path, _)) = pdf_catalog.as_ref() else {
        return;
    };
    if cur_path != &pdf_path {
        return;
    }
    let prev_idx = usize::try_from(ui.get_exercise_ocr_paper_idx()).ok();
    let prev_title = prev_idx
        .and_then(|i| ocr_papers.get(i))
        .map(|(t, _)| t.clone());
    let mut existing: HashMap<String, String> = ocr_papers
        .drain(..)
        .filter(|(_, body)| !body.is_empty())
        .collect();
    let names: Vec<slint::SharedString> = entries.iter().map(|e| e.title.as_str().into()).collect();
    *ocr_papers = entries
        .iter()
        .map(|e| {
            let body = existing.remove(&e.title).unwrap_or_default();
            (e.title.clone(), body)
        })
        .collect();
    let new_idx = prev_title
        .as_deref()
        .and_then(|t| entries.iter().position(|e| e.title == t))
        .or(prev_idx.filter(|&i| i < entries.len()))
        .unwrap_or(0);
    *pdf_catalog = Some((pdf_path, entries));

    ui.set_exercise_ocr_papers(slint::ModelRc::new(slint::VecModel::from(names)));
    ui.set_exercise_ocr_paper_idx(new_idx as i32);
    if ui.get_exercise_import_error().is_empty() && !ui.get_exercise_import_loading() {
        ui.set_exercise_import_notice(
            "已识别完整 PDF 试卷目录；点击列表其它试卷将按需识别。".into(),
        );
    }
}

/// 按需识别完目录中的某套试卷后，更新缓存状态与弹窗文本框。
pub fn apply_loaded_catalog_paper(
    ui: &crate::MainWindow,
    ocr_papers: &mut [(String, String)],
    idx: usize,
    text: String,
) {
    let title = if let Some(slot) = ocr_papers.get_mut(idx) {
        slot.1 = text.clone();
        slot.0.clone()
    } else {
        "所选试卷".to_string()
    };
    ui.set_exercise_ocr_paper_idx(idx as i32);
    ui.set_exercise_import_text(text.into());
    ui.set_exercise_import_error("".into());
    ui.set_status(format!("已识别「{title}」，请检查提取结果后导入").into());
}

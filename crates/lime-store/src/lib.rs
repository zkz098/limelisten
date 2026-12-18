//! 库与缓存：基于纯 Rust `redb`（库/进度/分析缓存/题目）。

mod schema;
#[cfg(test)]
mod tests;

use lime_core::{
    normalize_chapters, Chapter, ChapterLevel, ChapterSource, Error, MaterialExercise, Media,
    Result, Sentence,
};
use redb::{Database, ReadableDatabase, ReadableTable, WriteTransaction};
use schema::{
    decode_json, encode_json, now_ms, store_err, AnalysisRecord, MediaRecord, ANALYSIS_TABLE,
    CHAPTER_TABLE, EXERCISE_TABLE, KEY_NEXT_MEDIA_ID, KEY_SCHEMA_VERSION, LISTEN_STAT_TABLE,
    MEDIA_PATH_INDEX, MEDIA_TABLE, META_TABLE, PROGRESS_TABLE, SENTENCE_TABLE,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

pub use schema::{MediaItem, MediaUpsert, SCHEMA_VERSION};

#[derive(Clone)]
pub struct Store {
    db: Arc<Database>,
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(store_err)?;
            }
        }
        if is_legacy_sqlite_file(path) {
            backup_incompatible_db(path);
        }
        let db = match Database::create(path) {
            Ok(db) => db,
            Err(e) if !is_db_lock_error(&e.to_string()) && path.is_file() => {
                backup_incompatible_db(path);
                Database::create(path).map_err(store_err)?
            }
            Err(e) => return Err(store_err(e)),
        };
        let store = Self { db: Arc::new(db) };
        store.ensure_tables()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self> {
        let db = Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .map_err(store_err)?;
        let store = Self { db: Arc::new(db) };
        store.ensure_tables()?;
        Ok(store)
    }

    fn ensure_tables(&self) -> Result<()> {
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut meta = tx.open_table(META_TABLE).map_err(store_err)?;
            if meta.get(KEY_NEXT_MEDIA_ID).map_err(store_err)?.is_none() {
                meta.insert(KEY_NEXT_MEDIA_ID, 1u64).map_err(store_err)?;
            }
            meta.insert(KEY_SCHEMA_VERSION, SCHEMA_VERSION as u64)
                .map_err(store_err)?;
            tx.open_table(MEDIA_TABLE).map_err(store_err)?;
            tx.open_table(MEDIA_PATH_INDEX).map_err(store_err)?;
            tx.open_table(ANALYSIS_TABLE).map_err(store_err)?;
            tx.open_table(CHAPTER_TABLE).map_err(store_err)?;
            tx.open_table(SENTENCE_TABLE).map_err(store_err)?;
            tx.open_table(EXERCISE_TABLE).map_err(store_err)?;
            tx.open_table(PROGRESS_TABLE).map_err(store_err)?;
            tx.open_table(LISTEN_STAT_TABLE).map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// 新增或更新媒体，返回 media_id。
    pub fn upsert_media(
        &self,
        path: &str,
        size: i64,
        mtime: i64,
        duration_ms: i64,
        sample_rate: i64,
        channels: i64,
    ) -> Result<i64> {
        let tx = self.db.begin_write().map_err(store_err)?;
        let id = upsert_media_in_tx(
            &tx,
            &MediaUpsert {
                path: path.to_string(),
                size,
                mtime,
                duration_ms,
                sample_rate,
                channels,
            },
            now_ms(),
        )?;
        tx.commit().map_err(store_err)?;
        Ok(id)
    }

    /// 批量入库（文件夹扫描用）：单事务，避免每个文件一次落盘。
    pub fn upsert_media_batch(&self, items: &[MediaUpsert]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let tx = self.db.begin_write().map_err(store_err)?;
        let now = now_ms();
        for item in items {
            upsert_media_in_tx(&tx, item, now)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// 设置或清除媒体的自定义展示标题（如多轨 `.limepack` 内的曲目名）。
    pub fn set_media_title(&self, media_id: i64, title: Option<&str>) -> Result<()> {
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut media_table = tx.open_table(MEDIA_TABLE).map_err(store_err)?;
            let existing = media_table
                .get(media_id)
                .map_err(store_err)?
                .map(|g| decode_json::<MediaRecord>(g.value()))
                .transpose()?;
            if let Some(mut rec) = existing {
                rec.title = title
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let bytes = encode_json(&rec)?;
                media_table
                    .insert(media_id, bytes.as_slice())
                    .map_err(store_err)?;
            }
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    pub fn get_media_by_path(&self, path: &str) -> Result<Option<Media>> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let idx = tx.open_table(MEDIA_PATH_INDEX).map_err(store_err)?;
        let Some(id_guard) = idx.get(path).map_err(store_err)? else {
            return Ok(None);
        };
        let id = id_guard.value();
        let media = tx.open_table(MEDIA_TABLE).map_err(store_err)?;
        let Some(rec_guard) = media.get(id).map_err(store_err)? else {
            return Ok(None);
        };
        let rec: MediaRecord = decode_json(rec_guard.value())?;
        Ok(Some(Media {
            id: rec.id,
            path: rec.path,
            duration_ms: rec.duration_ms.max(0) as u64,
            sample_rate: rec.sample_rate.max(0) as u32,
            channels: rec.channels.max(0) as u16,
        }))
    }

    pub fn list_media(&self) -> Result<Vec<MediaItem>> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let media_table = tx.open_table(MEDIA_TABLE).map_err(store_err)?;
        let progress_table = tx.open_table(PROGRESS_TABLE).map_err(store_err)?;
        let chapter_table = tx.open_table(CHAPTER_TABLE).map_err(store_err)?;
        let stat_table = tx.open_table(LISTEN_STAT_TABLE).map_err(store_err)?;

        let mut plays_by_media: HashMap<i64, i64> = HashMap::new();
        for entry in stat_table.iter().map_err(store_err)? {
            let (k, v) = entry.map_err(store_err)?;
            let (media_id, _) = k.value();
            let (plays, _, _) = v.value();
            *plays_by_media.entry(media_id).or_default() += plays;
        }

        let mut records: Vec<MediaRecord> = Vec::new();
        for entry in media_table.iter().map_err(store_err)? {
            let (_, v) = entry.map_err(store_err)?;
            if let Ok(rec) = decode_json::<MediaRecord>(v.value()) {
                records.push(rec);
            }
        }
        records.sort_by(|a, b| b.added_at.cmp(&a.added_at).then_with(|| b.id.cmp(&a.id)));

        let mut items = Vec::with_capacity(records.len());
        for rec in records {
            let (pos_ms, chapter_ordinal) = match progress_table.get(rec.id).map_err(store_err)? {
                Some(g) => {
                    let (pos, ch, _) = g.value();
                    (pos.max(0) as u64, ch.max(0) as u32)
                }
                None => (0, 0),
            };
            let is_analyzed = match chapter_table.get(rec.id).map_err(store_err)? {
                Some(g) => decode_json::<Vec<Chapter>>(g.value())
                    .map(|cs| !cs.is_empty())
                    .unwrap_or(false),
                None => false,
            };
            let plays = plays_by_media.get(&rec.id).copied().unwrap_or(0).max(0) as u32;
            let filename = rec.title.clone().unwrap_or_else(|| {
                Path::new(&rec.path)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| rec.path.clone())
            });
            items.push(MediaItem {
                id: rec.id,
                path: rec.path,
                filename,
                duration_ms: rec.duration_ms.max(0) as u64,
                pos_ms,
                chapter_ordinal,
                is_analyzed,
                plays,
            });
        }
        Ok(items)
    }

    /// 全量替换（AI 切分结果 / `.limed` 缓存导入）。
    ///
    /// 人工锁定（`locked=true`）的章节**保留人工修正的时间**，但会被放到本次分析的
    /// 规范位置，匹配不上的人工章节按原顺序追加到末尾。
    pub fn replace_chapters(&self, media_id: i64, chapters: &[Chapter]) -> Result<()> {
        self.write_chapters(media_id, chapters, false)
    }

    /// 全量覆盖（含人工锁定行）：拆分/合并等人工作业后的权威列表。
    pub fn overwrite_chapters(&self, media_id: i64, chapters: &[Chapter]) -> Result<()> {
        self.write_chapters(media_id, chapters, true)
    }

    fn write_chapters(&self, media_id: i64, chapters: &[Chapter], force: bool) -> Result<()> {
        let normalized = normalize_chapters(chapters);
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(CHAPTER_TABLE).map_err(store_err)?;
            let final_list = if force {
                normalized
            } else {
                let existing: Vec<Chapter> = match table.get(media_id).map_err(store_err)? {
                    Some(g) => decode_json(g.value())?,
                    None => Vec::new(),
                };
                merge_locked_chapters(&existing, &normalized)
            };
            let bytes = encode_json(&final_list)?;
            table
                .insert(media_id, bytes.as_slice())
                .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// 读取章节列表，保证「材料 → 其题」规范顺序。
    pub fn load_chapters(&self, media_id: i64) -> Result<Vec<Chapter>> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let table = tx.open_table(CHAPTER_TABLE).map_err(store_err)?;
        let Some(guard) = table.get(media_id).map_err(store_err)? else {
            return Ok(Vec::new());
        };
        let chapters: Vec<Chapter> = decode_json(guard.value())?;
        Ok(normalize_chapters(&chapters))
    }

    pub fn save_sentences(&self, media_id: i64, sentences: &[Sentence]) -> Result<()> {
        let bytes = encode_json(sentences)?;
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(SENTENCE_TABLE).map_err(store_err)?;
            table
                .insert(media_id, bytes.as_slice())
                .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// 清空某音频的字幕/词缓存（章节保留）。
    pub fn clear_sentences(&self, media_id: i64) -> Result<()> {
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(SENTENCE_TABLE).map_err(store_err)?;
            table.remove(media_id).map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    pub fn load_sentences(&self, media_id: i64) -> Result<Vec<Sentence>> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let table = tx.open_table(SENTENCE_TABLE).map_err(store_err)?;
        let Some(g) = table.get(media_id).map_err(store_err)? else {
            return Ok(Vec::new());
        };
        decode_json(g.value())
    }

    pub fn save_exercises(&self, media_id: i64, exercises: &[MaterialExercise]) -> Result<()> {
        let bytes = encode_json(exercises)?;
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(EXERCISE_TABLE).map_err(store_err)?;
            table
                .insert(media_id, bytes.as_slice())
                .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    pub fn load_exercises(&self, media_id: i64) -> Result<Vec<MaterialExercise>> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let table = tx.open_table(EXERCISE_TABLE).map_err(store_err)?;
        let Some(g) = table.get(media_id).map_err(store_err)? else {
            return Ok(Vec::new());
        };
        decode_json(g.value())
    }

    pub fn delete_exercises(&self, media_id: i64) -> Result<()> {
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(EXERCISE_TABLE).map_err(store_err)?;
            table.remove(media_id).map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    pub fn save_analysis(
        &self,
        media_id: i64,
        model: &str,
        params_hash: &str,
        words_json_path: &str,
    ) -> Result<()> {
        let rec = AnalysisRecord {
            model: model.to_string(),
            params_hash: params_hash.to_string(),
            words_json_path: words_json_path.to_string(),
            created_at: now_ms(),
            version: SCHEMA_VERSION,
        };
        let bytes = encode_json(&rec)?;
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(ANALYSIS_TABLE).map_err(store_err)?;
            table
                .insert(media_id, bytes.as_slice())
                .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    /// 读取分析元信息 `(model, params_hash)`；没有记录时返回 `None`。
    pub fn load_analysis(&self, media_id: i64) -> Result<Option<(String, String)>> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let table = tx.open_table(ANALYSIS_TABLE).map_err(store_err)?;
        let Some(g) = table.get(media_id).map_err(store_err)? else {
            return Ok(None);
        };
        let rec: AnalysisRecord = decode_json(g.value())?;
        Ok(Some((rec.model, rec.params_hash)))
    }

    pub fn has_analysis(&self, media_id: i64) -> Result<bool> {
        Ok(!self.load_chapters(media_id)?.is_empty())
    }

    pub fn save_progress(&self, media_id: i64, pos_ms: u64, chapter_ordinal: u32) -> Result<()> {
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(PROGRESS_TABLE).map_err(store_err)?;
            table
                .insert(media_id, (pos_ms as i64, chapter_ordinal as i64, now_ms()))
                .map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }

    pub fn get_progress(&self, media_id: i64) -> Result<Option<(u64, u32)>> {
        let tx = self.db.begin_read().map_err(store_err)?;
        let table = tx.open_table(PROGRESS_TABLE).map_err(store_err)?;
        let Some(g) = table.get(media_id).map_err(store_err)? else {
            return Ok(None);
        };
        let (pos_ms, ch_ord, _) = g.value();
        Ok(Some((pos_ms.max(0) as u64, ch_ord.max(0) as u32)))
    }

    /// 题级微调。按规范顺序 `seq` 定位。
    pub fn update_chapter_range(
        &self,
        media_id: i64,
        seq: u32,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<()> {
        let mut chapters = self.load_chapters(media_id)?;
        let Some(ch) = chapters.iter_mut().find(|c| c.seq == seq) else {
            return Ok(());
        };
        ch.start_ms = start_ms;
        ch.end_ms = end_ms;
        ch.source = ChapterSource::Manual;
        ch.locked = true;
        self.overwrite_chapters(media_id, &chapters)
    }

    /// 在 `split_ms` 处把第 `seq` 章拆成两段（人工锁定，重跑分析不覆盖）。
    pub fn split_chapter(&self, media_id: i64, seq: u32, split_ms: u64) -> Result<bool> {
        let chapters = self.load_chapters(media_id)?;
        let Some(idx) = chapters.iter().position(|c| c.seq == seq) else {
            return Ok(false);
        };
        let cur = chapters[idx].clone();
        if split_ms <= cur.start_ms || split_ms >= cur.end_ms {
            return Ok(false);
        }

        let mut updated: Vec<Chapter> = chapters[..idx].to_vec();
        let mut first = cur.clone();
        first.end_ms = split_ms;
        first.source = ChapterSource::Manual;
        first.locked = true;
        updated.push(first);

        let mut second = cur;
        second.start_ms = split_ms;
        second.source = ChapterSource::Manual;
        second.locked = true;
        updated.push(second);
        updated.extend_from_slice(&chapters[idx + 1..]);

        let normalized = normalize_chapters(&updated);
        self.overwrite_chapters(media_id, &normalized)?;
        Ok(true)
    }

    /// 把第 `seq` 章与下一个同级兄弟合并（题并题、材料并材料）。
    pub fn merge_next_chapter(&self, media_id: i64, seq: u32) -> Result<bool> {
        let chapters = self.load_chapters(media_id)?;
        let Some(idx) = chapters.iter().position(|c| c.seq == seq) else {
            return Ok(false);
        };
        let cur = &chapters[idx];
        let next_idx = if cur.level == ChapterLevel::Material {
            match chapters[idx + 1..]
                .iter()
                .position(|c| c.level == ChapterLevel::Material)
            {
                Some(rel) => idx + 1 + rel,
                None => return Ok(false),
            }
        } else {
            let Some(next) = chapters.get(idx + 1) else {
                return Ok(false);
            };
            if next.level != cur.level || next.parent != cur.parent {
                return Ok(false);
            }
            idx + 1
        };
        let next = &chapters[next_idx];

        let mut updated: Vec<Chapter> = Vec::with_capacity(chapters.len() - 1);
        for (i, c) in chapters.iter().enumerate() {
            if i == next_idx {
                continue;
            }
            let mut c = c.clone();
            if i == idx {
                c.end_ms = c.end_ms.max(next.end_ms);
                c.source = ChapterSource::Manual;
                c.locked = true;
            } else if cur.level == ChapterLevel::Material && c.parent == Some(next_idx) {
                c.parent = Some(idx);
            }
            updated.push(c);
        }

        let normalized = normalize_chapters(&updated);
        self.overwrite_chapters(media_id, &normalized)?;
        Ok(true)
    }

    pub fn bump_stat(&self, media_id: i64, chapter_id: i64, loops: bool) -> Result<()> {
        let tx = self.db.begin_write().map_err(store_err)?;
        {
            let mut table = tx.open_table(LISTEN_STAT_TABLE).map_err(store_err)?;
            let key = (media_id, chapter_id);
            let (plays, loop_cnt, _) = table
                .get(key)
                .map_err(store_err)?
                .map(|g| g.value())
                .unwrap_or((0, 0, 0));
            let next = if loops {
                (plays, loop_cnt + 1, now_ms())
            } else {
                (plays + 1, loop_cnt, now_ms())
            };
            table.insert(key, next).map_err(store_err)?;
        }
        tx.commit().map_err(store_err)?;
        Ok(())
    }
}

fn is_legacy_sqlite_file(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 16];
    use std::io::Read;
    f.read_exact(&mut magic).is_ok() && &magic == b"SQLite format 3\0"
}

fn is_db_lock_error(msg: &str) -> bool {
    msg.contains("already open") || msg.contains("DatabaseAlreadyOpen") || msg.contains("lock")
}

fn backup_incompatible_db(path: &Path) {
    let ts = now_ms();
    let mut bak = path.as_os_str().to_os_string();
    bak.push(format!(".bak.{ts}"));
    let _ = std::fs::rename(path, Path::new(&bak));
}

fn find_relocated_media(
    media_table: &redb::Table<i64, &[u8]>,
    new_path: &str,
    size: i64,
) -> Result<Option<(i64, String, i64)>> {
    if size <= 0 {
        return Ok(None);
    }
    let Some(new_name) = Path::new(new_path).file_name() else {
        return Ok(None);
    };
    for entry in media_table.iter().map_err(store_err)? {
        let (_, v) = entry.map_err(store_err)?;
        let Ok(rec) = decode_json::<MediaRecord>(v.value()) else {
            continue;
        };
        let (old_base, _) = lime_core::split_pack_track_path(Path::new(&rec.path));
        if rec.size == size
            && Path::new(&rec.path).file_name() == Some(new_name)
            && !old_base.exists()
        {
            return Ok(Some((rec.id, rec.path, rec.added_at)));
        }
    }
    Ok(None)
}

fn upsert_media_in_tx(tx: &WriteTransaction, item: &MediaUpsert, now: i64) -> Result<i64> {
    let mut idx_table = tx.open_table(MEDIA_PATH_INDEX).map_err(store_err)?;
    let mut media_table = tx.open_table(MEDIA_TABLE).map_err(store_err)?;

    let existing_id = idx_table
        .get(item.path.as_str())
        .map_err(store_err)?
        .map(|g| g.value());

    let (id, added_at, old_title) = if let Some(id) = existing_id {
        let old_rec = media_table
            .get(id)
            .map_err(store_err)?
            .map(|g| decode_json::<MediaRecord>(g.value()))
            .transpose()?;
        let old_added = old_rec.as_ref().map(|r| r.added_at).unwrap_or(now);
        let old_title = old_rec.and_then(|r| r.title);
        (id, old_added, old_title)
    } else if let Some((old_id, old_path, old_added)) =
        find_relocated_media(&media_table, &item.path, item.size)?
    {
        let old_title = media_table
            .get(old_id)
            .map_err(store_err)?
            .map(|g| decode_json::<MediaRecord>(g.value()))
            .transpose()?
            .and_then(|r| r.title);
        let _ = idx_table.remove(old_path.as_str());
        idx_table
            .insert(item.path.as_str(), old_id)
            .map_err(store_err)?;
        (old_id, old_added, old_title)
    } else {
        let mut meta = tx.open_table(META_TABLE).map_err(store_err)?;
        let next_id = meta
            .get(KEY_NEXT_MEDIA_ID)
            .map_err(store_err)?
            .map(|g| g.value())
            .unwrap_or(1);
        meta.insert(KEY_NEXT_MEDIA_ID, next_id + 1)
            .map_err(store_err)?;
        idx_table
            .insert(item.path.as_str(), next_id as i64)
            .map_err(store_err)?;
        (next_id as i64, now, None)
    };

    let rec = MediaRecord {
        id,
        path: item.path.clone(),
        size: item.size,
        mtime: item.mtime,
        duration_ms: item.duration_ms,
        sample_rate: item.sample_rate,
        channels: item.channels,
        added_at,
        title: old_title,
    };
    let bytes = encode_json(&rec)?;
    media_table
        .insert(id, bytes.as_slice())
        .map_err(store_err)?;
    Ok(id)
}

fn merge_locked_chapters(existing: &[Chapter], incoming: &[Chapter]) -> Vec<Chapter> {
    let mut kept: Vec<Chapter> = existing.iter().filter(|c| c.locked).cloned().collect();
    if kept.is_empty() {
        return incoming.to_vec();
    }

    let mut out = Vec::with_capacity(incoming.len() + kept.len());
    for (i, c) in incoming.iter().enumerate() {
        let claim = kept.iter().position(|k| {
            k.is_material() == c.is_material() && k.parent == c.parent && k.ordinal == c.ordinal
        });
        if let Some(pos) = claim {
            let mut locked_ch = kept.remove(pos);
            locked_ch.seq = i as u32;
            locked_ch.parent = c.parent;
            out.push(locked_ch);
        } else {
            out.push(c.clone());
        }
    }

    for (k, mut tail_ch) in kept.into_iter().enumerate() {
        tail_ch.seq = (incoming.len() + k) as u32;
        out.push(tail_ch);
    }
    normalize_chapters(&out)
}

/// 播放进度异步写线程：UI 线程只投递，不阻塞界面。
///
/// 通过共享 `Store`（内部为 `Arc<redb::Database>`）在独立线程写入，
/// 避免同进程多次打开 `redb` 文件导致锁冲突。
pub struct ProgressSaver {
    tx: Option<Sender<(i64, u64, u32)>>,
    handle: Option<JoinHandle<()>>,
}

impl ProgressSaver {
    pub fn spawn(store: &Store) -> Result<Self> {
        let store = store.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name("lime-progress".into())
            .spawn(move || {
                while let Ok((media_id, pos_ms, chapter_ordinal)) = rx.recv() {
                    if let Err(e) = store.save_progress(media_id, pos_ms, chapter_ordinal) {
                        eprintln!("[lime-store] 进度保存失败: {e}");
                    }
                }
            })
            .map_err(|e| Error::Io(e.to_string()))?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    pub fn save(&self, media_id: i64, pos_ms: u64, chapter_ordinal: u32) {
        if let Some(tx) = &self.tx {
            let _ = tx.send((media_id, pos_ms, chapter_ordinal));
        }
    }
}

impl Drop for ProgressSaver {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

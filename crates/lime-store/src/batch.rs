//! 批量事务入库、批量写回与零反序列化缓存标记查询。

use crate::schema::{
    decode_json, encode_json, json_array_non_empty, now_ms, store_err, MediaRecord, TrackWriteBack,
    CHAPTER_TABLE, EXERCISE_TABLE, KEY_NEXT_MEDIA_ID, MEDIA_PATH_INDEX, MEDIA_TABLE, META_TABLE,
    SENTENCE_TABLE,
};
use crate::{merge_locked_chapters, MediaUpsert};
use lime_core::{normalize_chapters, Chapter, Result};
use redb::{Database, ReadableDatabase, ReadableTable, WriteTransaction};
use std::collections::HashMap;
use std::path::Path;

type RelocEntry = (i64, String, i64, Option<String>);
type RelocIndex = HashMap<(String, i64), Vec<RelocEntry>>;

fn normalized_title(title: Option<&str>) -> Option<String> {
    title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn filename_key(path: &str) -> Option<String> {
    Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
}

fn build_relocation_index(media_table: &redb::Table<i64, &[u8]>) -> Result<RelocIndex> {
    let mut index: RelocIndex = HashMap::new();
    for entry in media_table.iter().map_err(store_err)? {
        let (_, v) = entry.map_err(store_err)?;
        let Ok(rec) = decode_json::<MediaRecord>(v.value()) else {
            continue;
        };
        if rec.size <= 0 {
            continue;
        }
        let Some(name) = filename_key(&rec.path) else {
            continue;
        };
        index.entry((name, rec.size)).or_default().push((
            rec.id,
            rec.path,
            rec.added_at,
            rec.title,
        ));
    }
    Ok(index)
}

fn take_relocated_from_index(
    index: &mut RelocIndex,
    new_path: &str,
    size: i64,
) -> Option<RelocEntry> {
    if size <= 0 {
        return None;
    }
    let name = filename_key(new_path)?;
    let bucket = index.get_mut(&(name, size))?;
    let pos = bucket.iter().position(|(_, old_path, _, _)| {
        let (old_base, _) = lime_core::split_pack_track_path(Path::new(old_path));
        !old_base.exists()
    })?;
    Some(bucket.remove(pos))
}

fn upsert_existing_media(
    media_table: &mut redb::Table<i64, &[u8]>,
    item: &MediaUpsert,
    id: i64,
    now: i64,
) -> Result<i64> {
    let old_rec = media_table
        .get(id)
        .map_err(store_err)?
        .map(|g| decode_json::<MediaRecord>(g.value()))
        .transpose()?;
    let added_at = old_rec.as_ref().map(|r| r.added_at).unwrap_or(now);
    let old_title = old_rec.and_then(|r| r.title);
    let title = normalized_title(item.title.as_deref()).or(old_title);
    let rec = MediaRecord {
        id,
        path: item.path.clone(),
        size: item.size,
        mtime: item.mtime,
        duration_ms: item.duration_ms,
        sample_rate: item.sample_rate,
        channels: item.channels,
        added_at,
        title,
    };
    let bytes = encode_json(&rec)?;
    media_table
        .insert(id, bytes.as_slice())
        .map_err(store_err)?;
    Ok(id)
}

fn upsert_new_or_relocated(
    tx: &WriteTransaction,
    idx_table: &mut redb::Table<&str, i64>,
    media_table: &mut redb::Table<i64, &[u8]>,
    item: &MediaUpsert,
    now: i64,
    reloc_idx: &mut Option<RelocIndex>,
) -> Result<i64> {
    if reloc_idx.is_none() {
        *reloc_idx = Some(build_relocation_index(media_table)?);
    }
    let relocated = reloc_idx
        .as_mut()
        .and_then(|idx| take_relocated_from_index(idx, &item.path, item.size));

    let (id, added_at, old_title) = if let Some((old_id, old_path, old_added, title)) = relocated {
        let _ = idx_table.remove(old_path.as_str());
        idx_table
            .insert(item.path.as_str(), old_id)
            .map_err(store_err)?;
        (old_id, old_added, title)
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
        title: normalized_title(item.title.as_deref()).or(old_title),
    };
    let bytes = encode_json(&rec)?;
    media_table
        .insert(id, bytes.as_slice())
        .map_err(store_err)?;
    Ok(id)
}

pub(crate) fn upsert_media_in_tx_indexed(
    tx: &WriteTransaction,
    item: &MediaUpsert,
    now: i64,
    reloc_idx: &mut Option<RelocIndex>,
) -> Result<i64> {
    let mut idx_table = tx.open_table(MEDIA_PATH_INDEX).map_err(store_err)?;
    let mut media_table = tx.open_table(MEDIA_TABLE).map_err(store_err)?;
    let existing_id = idx_table
        .get(item.path.as_str())
        .map_err(store_err)?
        .map(|g| g.value());
    if let Some(id) = existing_id {
        upsert_existing_media(&mut media_table, item, id, now)
    } else {
        upsert_new_or_relocated(tx, &mut idx_table, &mut media_table, item, now, reloc_idx)
    }
}

pub(crate) fn upsert_media_batch_impl(db: &Database, items: &[MediaUpsert]) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let tx = db.begin_write().map_err(store_err)?;
    let now = now_ms();
    let mut reloc_idx = None;
    for item in items {
        upsert_media_in_tx_indexed(&tx, item, now, &mut reloc_idx)?;
    }
    tx.commit().map_err(store_err)?;
    Ok(())
}

pub(crate) fn write_back_tracks_batch_impl(db: &Database, tracks: &[TrackWriteBack]) -> Result<()> {
    if tracks.is_empty() {
        return Ok(());
    }
    let tx = db.begin_write().map_err(store_err)?;
    let now = now_ms();
    let mut reloc_idx = None;
    for tr in tracks {
        let mid = upsert_media_in_tx_indexed(&tx, &tr.media, now, &mut reloc_idx)?;
        if !tr.chapters.is_empty() {
            let normalized = normalize_chapters(&tr.chapters);
            let mut ch_table = tx.open_table(CHAPTER_TABLE).map_err(store_err)?;
            let existing: Vec<Chapter> = match ch_table.get(mid).map_err(store_err)? {
                Some(g) => decode_json(g.value())?,
                None => Vec::new(),
            };
            let merged = merge_locked_chapters(&existing, &normalized);
            let bytes = encode_json(&merged)?;
            ch_table.insert(mid, bytes.as_slice()).map_err(store_err)?;
        }
        if !tr.sentences.is_empty() {
            let bytes = encode_json(&tr.sentences)?;
            let mut se_table = tx.open_table(SENTENCE_TABLE).map_err(store_err)?;
            se_table.insert(mid, bytes.as_slice()).map_err(store_err)?;
        }
        if !tr.exercises.is_empty() {
            let bytes = encode_json(&tr.exercises)?;
            let mut ex_table = tx.open_table(EXERCISE_TABLE).map_err(store_err)?;
            ex_table.insert(mid, bytes.as_slice()).map_err(store_err)?;
        }
    }
    tx.commit().map_err(store_err)?;
    Ok(())
}

pub(crate) fn load_cache_flags_impl(db: &Database) -> Result<HashMap<String, (bool, bool, bool)>> {
    let tx = db.begin_read().map_err(store_err)?;
    let media_table = tx.open_table(MEDIA_TABLE).map_err(store_err)?;
    let chapter_table = tx.open_table(CHAPTER_TABLE).map_err(store_err)?;
    let sentence_table = tx.open_table(SENTENCE_TABLE).map_err(store_err)?;
    let exercise_table = tx.open_table(EXERCISE_TABLE).map_err(store_err)?;

    let mut map = HashMap::new();
    for entry in media_table.iter().map_err(store_err)? {
        let (_, v) = entry.map_err(store_err)?;
        let Ok(rec) = decode_json::<MediaRecord>(v.value()) else {
            continue;
        };
        let has_ch = chapter_table
            .get(rec.id)
            .map_err(store_err)?
            .is_some_and(|g| json_array_non_empty(g.value()));
        let has_sub = sentence_table
            .get(rec.id)
            .map_err(store_err)?
            .is_some_and(|g| json_array_non_empty(g.value()));
        let has_ex = exercise_table
            .get(rec.id)
            .map_err(store_err)?
            .is_some_and(|g| json_array_non_empty(g.value()));
        map.insert(rec.path, (has_ch, has_sub, has_ex));
    }
    Ok(map)
}

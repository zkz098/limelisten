//! 内置 ECDICT 预制词表（MIT License，skywind3000/ECDICT）加载与分组分页。

use std::io::Read;

pub const PRESET_GROUP_SIZE: usize = 50;

pub struct PresetListMeta {
    pub id: &'static str,
    pub label: &'static str,
    data: &'static [u8],
}

pub const PRESET_WORDLISTS: &[PresetListMeta] = &[
    PresetListMeta {
        id: "zk",
        label: "中考",
        data: include_bytes!("../assets/wordlists/zk.txt.zst"),
    },
    PresetListMeta {
        id: "gk",
        label: "高考",
        data: include_bytes!("../assets/wordlists/gk.txt.zst"),
    },
    PresetListMeta {
        id: "cet4",
        label: "四级",
        data: include_bytes!("../assets/wordlists/cet4.txt.zst"),
    },
    PresetListMeta {
        id: "cet6",
        label: "六级",
        data: include_bytes!("../assets/wordlists/cet6.txt.zst"),
    },
    PresetListMeta {
        id: "ky",
        label: "考研",
        data: include_bytes!("../assets/wordlists/ky.txt.zst"),
    },
    PresetListMeta {
        id: "ielts",
        label: "雅思",
        data: include_bytes!("../assets/wordlists/ielts.txt.zst"),
    },
    PresetListMeta {
        id: "toefl",
        label: "托福",
        data: include_bytes!("../assets/wordlists/toefl.txt.zst"),
    },
    PresetListMeta {
        id: "oxford",
        label: "牛津3000",
        data: include_bytes!("../assets/wordlists/oxford.txt.zst"),
    },
];

pub fn find_preset(id: &str) -> Option<&'static PresetListMeta> {
    PRESET_WORDLISTS.iter().find(|p| p.id == id)
}

/// 解压指定预制词表并返回全部词条行。
pub fn load_preset_lines(id: &str) -> Vec<String> {
    let Some(meta) = find_preset(id) else {
        return Vec::new();
    };
    let mut decoded = String::new();
    if let Ok(mut dec) = zstd::stream::read::Decoder::new(meta.data) {
        let _ = dec.read_to_string(&mut decoded);
    }
    decoded
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect()
}

pub fn total_groups(total_lines: usize) -> usize {
    if total_lines == 0 {
        0
    } else {
        total_lines.div_ceil(PRESET_GROUP_SIZE)
    }
}

pub fn slice_group(lines: &[String], group_idx: usize) -> String {
    let total = total_groups(lines.len());
    if total == 0 {
        return String::new();
    }
    let idx = group_idx.min(total - 1);
    let start = idx * PRESET_GROUP_SIZE;
    let end = (start + PRESET_GROUP_SIZE).min(lines.len());
    lines[start..end].join("\n")
}

#[cfg(test)]
mod tests {
    use super::{load_preset_lines, slice_group, total_groups, PRESET_WORDLISTS};

    #[test]
    fn all_embedded_presets_decompress_non_empty() {
        for p in PRESET_WORDLISTS {
            let lines = load_preset_lines(p.id);
            assert!(
                lines.len() >= 1000,
                "preset {} expected >= 1000 words, got {}",
                p.id,
                lines.len()
            );
        }
    }

    #[test]
    fn group_slicing_works() {
        let lines = load_preset_lines("zk");
        let groups = total_groups(lines.len());
        assert!(groups >= 30);
        let g0 = slice_group(&lines, 0);
        assert_eq!(g0.lines().count(), 50);
    }
}

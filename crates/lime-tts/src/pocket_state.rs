//! Pocket TTS `bundle.json` 元数据解析、ONNX 状态张量初始化与 `.safetensors` 音色状态加载。

use lime_core::{Error, Result};
use ndarray::{ArrayD, IxDyn};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct BundleMeta {
    pub sample_rate: u32,
    pub frame_rate: f32,
    pub latent_dim: usize,
    pub conditioning_dim: usize,
    #[serde(default = "default_max_token_per_chunk")]
    pub max_token_per_chunk: usize,
    #[serde(default)]
    pub remove_semicolons: bool,
    #[serde(default)]
    pub pad_with_spaces_for_short_inputs: bool,
    #[serde(default)]
    pub model_recommended_frames_after_eos: Option<usize>,
    #[serde(default)]
    pub predefined_voices: Vec<String>,
    pub flow_lm_state_manifest: Vec<StateEntry>,
    pub mimi_state_manifest: Vec<StateEntry>,
}

fn default_max_token_per_chunk() -> usize {
    50
}

#[derive(Debug, Clone, Deserialize)]
pub struct StateEntry {
    pub dtype: String,
    pub fill: String,
    pub index: usize,
    pub input_name: String,
    pub key: String,
    pub module: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub enum StateTensor {
    F32(ArrayD<f32>),
    I64(ArrayD<i64>),
    Bool(ArrayD<bool>),
}

impl BundleMeta {
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::Tts(format!("读取 bundle.json 失败 {}: {e}", path.display())))?;
        serde_json::from_str(&raw).map_err(|e| Error::Tts(format!("解析 bundle.json 失败: {e}")))
    }
}

pub fn init_state(manifest: &[StateEntry]) -> Result<Vec<(String, StateTensor)>> {
    let mut out = Vec::with_capacity(manifest.len());
    for entry in manifest {
        let tensor = make_filled_tensor(&entry.shape, &entry.dtype, &entry.fill)?;
        out.push((entry.input_name.clone(), tensor));
    }
    Ok(out)
}

fn make_filled_tensor(shape: &[usize], dtype: &str, fill: &str) -> Result<StateTensor> {
    let total: usize = shape.iter().product();
    let dyn_shape = IxDyn(shape);
    match dtype {
        "float32" => {
            let val = match fill {
                "nan" => f32::NAN,
                "ones" => 1.0,
                _ => 0.0,
            };
            let arr = ArrayD::from_elem(dyn_shape, val);
            debug_assert_eq!(arr.len(), total);
            Ok(StateTensor::F32(arr))
        }
        "int64" => {
            let val = if fill == "ones" { 1i64 } else { 0i64 };
            Ok(StateTensor::I64(ArrayD::from_elem(dyn_shape, val)))
        }
        "bool" => {
            let val = fill == "ones";
            Ok(StateTensor::Bool(ArrayD::from_elem(dyn_shape, val)))
        }
        other => Err(Error::Tts(format!("不支持的状态张量 dtype: {other}"))),
    }
}

#[derive(Debug, Deserialize)]
struct SafetensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

enum ParsedTensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}

struct ParsedTensor {
    shape: Vec<usize>,
    data: ParsedTensorData,
}

fn parse_safetensors(bytes: &[u8]) -> Result<HashMap<String, ParsedTensor>> {
    if bytes.len() < 8 {
        return Err(Error::Tts("safetensors 文件过短".into()));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::Tts("safetensors 头部越界".into()))?;
    let header_str = std::str::from_utf8(&bytes[8..header_end])
        .map_err(|_| Error::Tts("safetensors 头非 UTF-8".into()))?;
    let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
        .map_err(|e| Error::Tts(format!("解析 safetensors 头失败: {e}")))?;

    let payload = &bytes[header_end..];
    let mut out = HashMap::with_capacity(raw_map.len());
    for (name, val) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        let meta: SafetensorMeta = serde_json::from_value(val)
            .map_err(|e| Error::Tts(format!("解析张量 {name} 元数据失败: {e}")))?;
        let [start, end] = meta.data_offsets;
        if start > end || end > payload.len() {
            return Err(Error::Tts(format!("safetensors 张量 {name} 数据偏移越界")));
        }
        let slice = &payload[start..end];
        let data = decode_tensor_bytes(&meta.dtype, slice, &name)?;
        out.insert(
            name,
            ParsedTensor {
                shape: meta.shape,
                data,
            },
        );
    }
    Ok(out)
}

fn decode_tensor_bytes(dtype: &str, slice: &[u8], name: &str) -> Result<ParsedTensorData> {
    match dtype {
        "F32" => {
            if !slice.len().is_multiple_of(4) {
                return Err(Error::Tts(format!("{name} F32 字节数异常")));
            }
            let vals = slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            Ok(ParsedTensorData::F32(vals))
        }
        "BF16" => {
            if !slice.len().is_multiple_of(2) {
                return Err(Error::Tts(format!("{name} BF16 字节数异常")));
            }
            let vals = slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
                .collect();
            Ok(ParsedTensorData::F32(vals))
        }
        "I64" => {
            if !slice.len().is_multiple_of(8) {
                return Err(Error::Tts(format!("{name} I64 字节数异常")));
            }
            let vals = slice
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| i64::from_le_bytes(b))
                .collect();
            Ok(ParsedTensorData::I64(vals))
        }
        "BOOL" | "U8" => Ok(ParsedTensorData::Bool(
            slice.iter().map(|&b| b != 0).collect(),
        )),
        other => Err(Error::Tts(format!(
            "不支持的 safetensors dtype {other} ({name})"
        ))),
    }
}

/// 从 `.safetensors` 预计算音色文件加载并适配 `flow_lm_state_manifest` 状态张量。
pub fn load_voice_state_from_safetensors(
    path: &Path,
    manifest: &[StateEntry],
) -> Result<Vec<(String, StateTensor)>> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::Tts(format!("读取音色文件失败 {}: {e}", path.display())))?;
    let tensors = parse_safetensors(&bytes)?;
    let mut state = init_state(manifest)?;

    for (idx, entry) in manifest.iter().enumerate() {
        let full_key = format!("{}/{}", entry.module, entry.key);
        if let Some(src) = tensors.get(&full_key) {
            adapt_into_target(&mut state[idx].1, src, entry)?;
        } else if entry.key == "step" {
            if let Some(derived) = derive_step_for_module(&tensors, &entry.module) {
                state[idx].1 = StateTensor::I64(
                    ArrayD::from_shape_vec(IxDyn(&[1]), vec![derived])
                        .map_err(|e| Error::Tts(format!("构造 step 张量失败: {e}")))?,
                );
            }
        }
    }
    Ok(state)
}

fn derive_step_for_module(tensors: &HashMap<String, ParsedTensor>, module: &str) -> Option<i64> {
    let offset_key = format!("{module}/offset");
    let end_offset_key = format!("{module}/end_offset");
    if !tensors.contains_key(&end_offset_key) {
        if let Some(t) = tensors.get(&offset_key) {
            if let ParsedTensorData::I64(vals) = &t.data {
                if let Some(&v) = vals.first() {
                    return Some(v);
                }
            }
        }
    }
    let current_end_key = format!("{module}/current_end");
    if let Some(t) = tensors.get(&current_end_key) {
        return Some(t.shape.first().copied().unwrap_or(0) as i64);
    }
    None
}

fn adapt_into_target(
    target: &mut StateTensor,
    src: &ParsedTensor,
    entry: &StateEntry,
) -> Result<()> {
    match (target, &src.data) {
        (StateTensor::F32(dst), ParsedTensorData::F32(vals)) => {
            copy_prefix_nd(dst, &src.shape, vals, &entry.shape);
            Ok(())
        }
        (StateTensor::I64(dst), ParsedTensorData::I64(vals)) => {
            copy_prefix_nd(dst, &src.shape, vals, &entry.shape);
            Ok(())
        }
        (StateTensor::Bool(dst), ParsedTensorData::Bool(vals)) => {
            copy_prefix_nd(dst, &src.shape, vals, &entry.shape);
            Ok(())
        }
        _ => Err(Error::Tts(format!(
            "音色张量 {} 类型与状态定义 {} 不匹配",
            entry.input_name, entry.dtype
        ))),
    }
}

fn copy_prefix_nd<T: Copy>(
    dst: &mut ArrayD<T>,
    src_shape: &[usize],
    src_data: &[T],
    dst_shape: &[usize],
) {
    let dst_total: usize = dst_shape.iter().product();
    if src_shape == dst_shape || src_data.len() == dst_total {
        if let Some(dst_slice) = dst.as_slice_mut() {
            let n = dst_slice.len().min(src_data.len());
            dst_slice[..n].copy_from_slice(&src_data[..n]);
            return;
        }
    }
    if src_shape.len() != dst_shape.len() || src_data.is_empty() || dst_total == 0 {
        return;
    }
    let overlap: Vec<usize> = src_shape
        .iter()
        .zip(dst_shape.iter())
        .map(|(&s, &d)| s.min(d))
        .collect();
    if overlap.contains(&0) {
        return;
    }

    let src_strides = row_major_strides(src_shape);
    let dst_strides = row_major_strides(dst_shape);
    let Some(dst_slice) = dst.as_slice_mut() else {
        return;
    };
    let copy_elems: usize = overlap.iter().product();
    let mut coord = vec![0usize; overlap.len()];
    for _ in 0..copy_elems {
        let s_idx: usize = coord.iter().zip(&src_strides).map(|(c, st)| c * st).sum();
        let d_idx: usize = coord.iter().zip(&dst_strides).map(|(c, st)| c * st).sum();
        dst_slice[d_idx] = src_data[s_idx];

        for axis in (0..overlap.len()).rev() {
            coord[axis] += 1;
            if coord[axis] < overlap[axis] {
                break;
            }
            coord[axis] = 0;
        }
    }
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_safetensors(entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, dtype, shape, raw) in entries {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let mut header_bytes = serde_json::to_vec(&header).unwrap();
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn loads_safetensors_with_prefix_copy_and_derived_step() {
        let dir = std::env::temp_dir().join(format!("lime_pocket_state_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("voice.safetensors");

        let mut cache_bytes = Vec::new();
        for val in [1.0f32, 2.0, 3.0, 4.0] {
            cache_bytes.extend_from_slice(&val.to_le_bytes());
        }
        let offset_bytes = 2i64.to_le_bytes().to_vec();
        let st_bytes = build_test_safetensors(&[
            (
                "transformer.layers.0.self_attn/cache",
                "F32",
                vec![2, 1, 2, 1, 1],
                cache_bytes,
            ),
            (
                "transformer.layers.0.self_attn/offset",
                "I64",
                vec![1],
                offset_bytes,
            ),
        ]);
        std::fs::write(&path, st_bytes).unwrap();

        let manifest = vec![
            StateEntry {
                dtype: "float32".into(),
                fill: "nan".into(),
                index: 0,
                input_name: "state_0".into(),
                key: "cache".into(),
                module: "transformer.layers.0.self_attn".into(),
                shape: vec![2, 1, 4, 1, 1],
            },
            StateEntry {
                dtype: "int64".into(),
                fill: "zeros".into(),
                index: 1,
                input_name: "state_1".into(),
                key: "step".into(),
                module: "transformer.layers.0.self_attn".into(),
                shape: vec![1],
            },
        ];

        let loaded = load_voice_state_from_safetensors(&path, &manifest).unwrap();
        match &loaded[0].1 {
            StateTensor::F32(arr) => {
                assert_eq!(arr[[0, 0, 0, 0, 0]], 1.0);
                assert_eq!(arr[[0, 0, 1, 0, 0]], 2.0);
                assert!(arr[[0, 0, 2, 0, 0]].is_nan());
                assert_eq!(arr[[1, 0, 0, 0, 0]], 3.0);
                assert_eq!(arr[[1, 0, 1, 0, 0]], 4.0);
            }
            _ => panic!("expected F32"),
        }
        match &loaded[1].1 {
            StateTensor::I64(arr) => assert_eq!(arr[[0]], 2),
            _ => panic!("expected I64"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

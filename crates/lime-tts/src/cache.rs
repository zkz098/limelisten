//! 单词合成结果内存缓存（按词+音色+语速哈希，避免重复推理）。

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub text: String,
    pub voice: String,
    pub speed_milli: u32,
}

pub struct AudioCache {
    capacity: usize,
    map: HashMap<CacheKey, Arc<Vec<f32>>>,
    order: VecDeque<CacheKey>,
}

impl AudioCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn get(&mut self, key: &CacheKey) -> Option<Arc<Vec<f32>>> {
        let val = self.map.get(key).cloned()?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key.clone());
        }
        Some(val)
    }

    pub fn insert(&mut self, key: CacheKey, samples: Arc<Vec<f32>>) {
        if self.map.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        } else if self.map.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, samples);
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }
}

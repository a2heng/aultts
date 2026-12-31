//! FST 应用：无 epsilon 环的加权最短路。
//!
//! 与 kaldifst 的 `TextNormalizer::Normalize` 等价：
//!   输入转线性 FST -> compose 规则 -> shortest path -> 按字节解码。
//!
//! 这里不 materialize 组合，而是直接对 (state, input_pos) 做记忆化最短路径。
//! 规则 FST 的弧要么消费一个输入字节（ilabel != 0），要么是输入 epsilon
//!（ilabel == 0，只产出）。权重是热带半环，取最小代价。


use rustfst::fst_traits::SerializableFst;
use rustfst::prelude::*;
use rustfst::trs::Trs;

#[derive(Clone, Copy)]
pub struct Arc {
    pub ilabel: u32,
    pub olabel: u32,
    pub next: u32,
    pub weight: f32,
}

pub struct Rule {
    arcs: Vec<Vec<Arc>>,
    start: u32,
    finals: Vec<Option<f32>>,
}

impl Rule {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let fst: VectorFst<TropicalWeight> =
            VectorFst::load(data).map_err(|e| format!("read fst: {e}"))?;
        let n = fst.num_states();
        let mut arcs = vec![Vec::new(); n];
        for s in 0..n as u32 {
            if let Ok(trs) = fst.get_trs(s) {
                for a in trs.trs() {
                    arcs[s as usize].push(Arc {
                        ilabel: a.ilabel,
                        olabel: a.olabel,
                        next: a.nextstate as u32,
                        weight: a.weight.value().clone(),
                    });
                }
            }
        }
        let finals = (0..n as u32)
            .map(|s| {
                fst.final_weight(s)
                    .ok()
                    .flatten()
                    .map(|w| w.value().clone())
            })
            .collect();
        Ok(Self {
            arcs,
            start: fst.start().ok_or("fst has no start")? as u32,
            finals,
        })
    }

    pub fn num_states(&self) -> usize {
        self.arcs.len()
    }

    pub fn label_stats(&self) -> (u32, u32, usize, usize, f32, f32) {
        let mut max_i = 0u32;
        let mut max_o = 0u32;
        let mut big_i = 0usize;
        let mut big_o = 0usize;
        let mut min_w = f32::INFINITY;
        let mut max_w = f32::NEG_INFINITY;
        for v in &self.arcs {
            for a in v {
                max_i = max_i.max(a.ilabel);
                max_o = max_o.max(a.olabel);
                if a.ilabel > 255 { big_i += 1; }
                if a.olabel > 255 { big_o += 1; }
                min_w = min_w.min(a.weight);
                max_w = max_w.max(a.weight);
            }
        }
        (max_i, max_o, big_i, big_o, min_w, max_w)
    }

    /// 对 `text` 应用规则，返回最优输出。
    pub fn apply(&self, text: &str) -> Option<String> {
        self.apply_with_stats(text).0
    }

    pub fn apply_with_stats(&self, text: &str) -> (Option<String>, usize) {
        use rustc_hash::FxHashMap;

        const FINAL: u32 = u32::MAX;

        struct Ctx<'a> {
            rule: &'a Rule,
            bytes: &'a [u8],
            memo: FxHashMap<(u32, usize), Option<(f32, u32)>>,
        }

        impl<'a> Ctx<'a> {
            /// 返回 (最小代价, 选择的弧下标)；FINAL 表示到此结束。
            fn dfs(&mut self, pos: usize, state: u32) -> Option<(f32, u32)> {
                if pos == self.bytes.len() {
                    if let Some(w) = self.rule.finals[state as usize] {
                        return Some((w, FINAL));
                    }
                }
                if let Some(v) = self.memo.get(&(state, pos)) {
                    return *v;
                }

                let b = if pos < self.bytes.len() {
                    Some(self.bytes[pos] as u32)
                } else {
                    None
                };
                let mut best: Option<(f32, u32)> = None;
                for (ai, a) in self.rule.arcs[state as usize].iter().enumerate() {
                    let next_pos = if a.ilabel == 0 {
                        pos
                    } else if Some(a.ilabel) == b {
                        pos + 1
                    } else {
                        continue;
                    };
                    if let Some((c, _)) = self.dfs(next_pos, a.next) {
                        let total = a.weight + c;
                        if best.map_or(true, |(bc, _)| total < bc) {
                            best = Some((total, ai as u32));
                        }
                    }
                }
                self.memo.insert((state, pos), best);
                best
            }
        }

        let mut ctx = Ctx {
            rule: self,
            bytes: text.as_bytes(),
            memo: FxHashMap::default(),
        };
        let Some((_, first)) = ctx.dfs(0, self.start) else {
            return (None, 0);
        };

        // 回溯：memo 里存的是每步选择的弧，不再 clone 输出
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut state = self.start;
        let mut choice = first;
        loop {
            if choice == FINAL {
                break;
            }
            let a = self.arcs[state as usize][choice as usize];
            if a.olabel != 0 {
                out.push(a.olabel as u8);
            }
            if a.ilabel != 0 {
                pos += 1;
            }
            state = a.next;
            match ctx.memo.get(&(state, pos)) {
                Some(Some((_, c))) => choice = *c,
                _ => break,
            }
        }
        (
            Some(String::from_utf8_lossy(&out).to_string()),
            ctx.memo.len(),
        )
    }
}

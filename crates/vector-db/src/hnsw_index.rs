use std::{
    cmp::{Reverse, min},
    collections::BinaryHeap,
};

use rand::{RngExt, SeedableRng};

use crate::metric::{Dist, Metric};

/// Identifies a vector within an index.
pub type PointId = usize;

/// A hierarchical navigable small-world index for approximate nearest-neighbour search.
///
/// ```
/// use vector_db::{Dist, HnswIndex, HnswParameters, InMemoryStore, SelectNeighboursSimple, l2};
///
/// let params = HnswParameters {
///     ef_construction: 64,
///     m: 16,
///     m_max: 16,
///     m_max0: 32,
///     ml: 1.0 / 16_f64.ln(),
/// };
/// let store = InMemoryStore::new(2, l2::Scalar);
/// let mut index = HnswIndex::new(params, store, SelectNeighboursSimple, 42);
/// index.insert(vec![0.0, 0.0])?;
/// index.insert(vec![3.0, 4.0])?;
///
/// let nearest = index.k_nn_search(vec![3.0, 4.0], 1, 16)?;
/// assert_eq!(nearest, vec![(Dist::new(0.0), 1)]);
/// # Ok::<(), vector_db::HnswError>(())
/// ```
pub struct HnswIndex<S: SelectNeighbours<V>, V: VectorStore> {
    params: HnswParameters,

    store: V,
    layers: Vec<Vec<Vec<(Dist, PointId)>>>,
    selector: S,

    entry_point: Option<(PointId, usize)>,

    visited_list: VisitedList,
    candidates: BinaryHeap<Reverse<(Dist, PointId)>>,
    results: BinaryHeap<(Dist, PointId)>,
    rng: rand::rngs::StdRng,
}

/// Controls graph construction and the distribution of insertion levels.
pub struct HnswParameters {
    /// Candidate pool size during construction.
    pub ef_construction: usize,
    /// Target number of neighbours selected for each new point per layer.
    pub m: usize,
    /// Maximum number of neighbours used when pruning upper-layer connections.
    pub m_max: usize,
    /// Maximum number of neighbours used when pruning base-layer connections.
    pub m_max0: usize,
    /// Level sampling multiplier, typically `1.0 / ln(m)` for `m > 1`.
    pub ml: f64,
}

impl<S: SelectNeighbours<V>, V: VectorStore> HnswIndex<S, V> {
    /// Creates an empty index with a seed for level sampling.
    ///
    /// # Panics
    ///
    /// Panics if the store is nonempty.
    pub fn new(params: HnswParameters, store: V, selector: S, seed: u64) -> Self {
        assert!(
            store.is_empty(),
            "a new index requires an empty vector store"
        );
        Self {
            params,
            store,
            layers: Vec::new(),
            selector,
            entry_point: None,
            visited_list: VisitedList::new(),
            candidates: BinaryHeap::new(),
            results: BinaryHeap::new(),
            rng: rand::rngs::StdRng::seed_from_u64(seed),
        }
    }

    /// Inserts a vector with the dimension configured by the store.
    pub fn insert(&mut self, q: Vec<f32>) -> Result<(), HnswError> {
        if q.len() != self.store.dim() {
            return Err(HnswError::DimensionMismatch {
                expected: self.store.dim(),
                actual: q.len(),
            });
        }
        let id = self.store.push(q);

        let l = {
            let u = 1.0 - self.rng.random::<f64>();
            (-u.ln() * self.params.ml).floor() as usize
        };

        for layer in &mut self.layers {
            layer.push(Vec::new());
        }
        for _ in self.layers.len()..=l {
            self.layers.push(vec![Vec::new(); id + 1]);
        }

        if let Some((e, height)) = self.entry_point {
            let mut ep = vec![e];

            for lc in (l + 1..=height).rev() {
                self.search_layer(id, &ep, 1, lc);
                let (_, new) = self.results.pop().expect("expected layer to return vector");
                ep = vec![new];
            }

            for lc in (0..=min(l, height)).rev() {
                self.search_layer(id, &ep, self.params.ef_construction, lc);

                let neighbours = self.selector.select(
                    id,
                    self.results.as_slice(),
                    self.params.m,
                    &self.store,
                    &self.layers[lc],
                );
                for &(d, e) in &neighbours {
                    self.layers[lc][e].push((d, id));
                    self.layers[lc][id].push((d, e));
                }

                let m_max = match lc {
                    0 => self.params.m_max0,
                    _ => self.params.m_max,
                };
                for &(_, e) in &neighbours {
                    if self.layers[lc][e].len() > m_max {
                        self.layers[lc][e] = self.selector.select(
                            e,
                            &self.layers[lc][e],
                            m_max,
                            &self.store,
                            &self.layers[lc],
                        );
                    }
                }

                ep = self.results.iter().map(|&(_, e)| e).collect();
            }

            // update the index entrypoint if l is higher than the height before insert.
            if l > height {
                self.entry_point = Some((id, l));
            }
            Ok(())
        } else {
            self.entry_point = Some((id, l));
            Ok(())
        }
    }

    fn search_layer(&mut self, q: PointId, ep: &[PointId], ef: usize, lc: usize) -> () {
        self.visited_list.reset(self.store.len());
        self.candidates.clear();
        self.results.clear();

        for &id in ep {
            self.visited_list.insert(id);
            let d = self.store.dist(q, id);
            self.candidates.push(Reverse((d, id)));
            self.results.push((d, id));
        }

        while let Some(Reverse((dc, c))) = self.candidates.pop() {
            let &(df, _) = self.results.peek().unwrap();
            if dc > df {
                break;
            }
            for &(_, e) in &self.layers[lc][c] {
                if self.visited_list.insert(e) {
                    let &(df, _) = self.results.peek().unwrap();
                    let de = self.store.dist(e, q);
                    if de < df || self.results.len() < ef {
                        self.candidates.push(Reverse((de, e)));
                        self.results.push((de, e));
                        if self.results.len() > ef {
                            self.results.pop().unwrap();
                        }
                    }
                }
            }
        }
    }

    /// Returns up to `k` neighbours as `(distance, point_id)` pairs in ascending distance order.
    ///
    /// The base-layer search uses a candidate pool of at least `k`, even if `ef` is smaller.
    pub fn k_nn_search(
        &mut self,
        q: Vec<f32>,
        k: usize,
        ef: usize,
    ) -> Result<Vec<(Dist, PointId)>, HnswError> {
        if q.len() != self.store.dim() {
            return Err(HnswError::DimensionMismatch {
                expected: self.store.dim(),
                actual: q.len(),
            });
        }
        let Some((e, h)) = self.entry_point else {
            return Ok(Vec::new());
        };

        let id = self.store.push(q);

        let mut ep = vec![e];
        for lc in (1..=h).rev() {
            self.search_layer(id, &ep, 1, lc);
            let &(_, nearest) = self
                .results
                .peek()
                .expect("expected layer to return vector");
            ep[0] = nearest;
        }
        self.search_layer(id, &ep, ef.max(k), 0);

        let mut nearest = self.results.as_slice().to_vec();
        nearest.sort_unstable();
        nearest.truncate(k);

        self.store.pop();
        Ok(nearest)
    }
}

struct VisitedList {
    marks: Vec<u16>,
    epoch: u16,
}

impl VisitedList {
    pub fn new() -> Self {
        Self {
            marks: Vec::new(),
            epoch: 0,
        }
    }

    pub fn reset(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0)
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1
        }
    }

    pub fn insert(&mut self, q: PointId) -> bool {
        let mark = &mut self.marks[q];
        if *mark == self.epoch {
            false
        } else {
            *mark = self.epoch;
            true
        }
    }
}

/// Chooses which connections to keep when building or pruning the graph.
pub trait SelectNeighbours<V: VectorStore> {
    /// Selects up to `m` neighbours of `q` from the candidates and their connections in `layer`.
    /// The selected point IDs must belong to that layer and differ from `q`.
    fn select(
        &self,
        q: PointId,
        candidates: &[(Dist, PointId)],
        m: usize,
        store: &V,
        layer: &[Vec<(Dist, PointId)>],
    ) -> Vec<(Dist, PointId)>;
}

/// Selects the closest candidates by distance.
pub struct SelectNeighboursSimple;
impl<V: VectorStore> SelectNeighbours<V> for SelectNeighboursSimple {
    fn select(
        &self,
        _q: PointId,
        candidates: &[(Dist, PointId)],
        m: usize,
        _store: &V,
        _layer: &[Vec<(Dist, PointId)>],
    ) -> Vec<(Dist, PointId)> {
        let mut neighbours = candidates.to_vec();
        if neighbours.len() > m {
            neighbours.select_nth_unstable(m);
            neighbours.truncate(m);
        }
        neighbours
    }
}

/// Favours neighbours that are closer to the query than to any already-selected neighbour.
pub struct SelectNeighboursHeuristic {
    /// Also consider neighbours of the supplied candidates.
    pub extend_candidates: bool,
    /// Fill remaining slots with candidates rejected by the heuristic.
    pub keep_pruned_connections: bool,
}

impl<V: VectorStore> SelectNeighbours<V> for SelectNeighboursHeuristic {
    fn select(
        &self,
        q: PointId,
        candidates: &[(Dist, PointId)],
        m: usize,
        store: &V,
        layer: &[Vec<(Dist, PointId)>],
    ) -> Vec<(Dist, PointId)> {
        let w = if self.extend_candidates {
            let mut extended: Vec<usize> = Vec::with_capacity(candidates.len() * m);
            for &(_, c) in candidates {
                for &(_, ea) in &layer[c] {
                    if ea != q {
                        extended.push(ea);
                    }
                }
            }
            extended.sort_unstable();
            extended.dedup();
            let mut w: Vec<(Dist, PointId)> = Vec::with_capacity(extended.len() + candidates.len());
            w.extend(extended.iter().map(|&p| (store.dist(p, q), p)));
            w.extend(candidates.iter());
            w.sort_unstable();
            w.dedup();
            w
        } else {
            let mut w = candidates.to_vec();
            w.sort_unstable();
            w
        };

        let mut r: Vec<(Dist, PointId)> = Vec::with_capacity(m);
        let mut wd: Vec<(Dist, PointId)> = Vec::new();

        for (d, p) in w {
            if r.len() >= m {
                break;
            }
            if r.iter().all(|&(_, rp)| d < store.dist(p, rp)) {
                r.push((d, p));
            } else if self.keep_pruned_connections {
                wd.push((d, p));
            }
        }

        if self.keep_pruned_connections {
            let room = m.saturating_sub(r.len());
            r.extend(wd.into_iter().take(room));
        }
        r
    }
}

/// Stores fixed-dimensional vectors and computes distances between them.
///
/// IDs must be zero-based positions. Each push returns the previous length and each
/// pop removes the last vector. Search relies on this behaviour for temporary queries.
pub trait VectorStore {
    fn dim(&self) -> usize;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn push(&mut self, v: Vec<f32>) -> PointId;
    fn pop(&mut self) -> Option<Vec<f32>>;
    fn get(&self, i: PointId) -> Option<&Vec<f32>>;
    fn dist(&self, a: PointId, b: PointId) -> Dist;
}

/// Keeps every vector in memory and uses its position as its ID.
pub struct InMemoryStore<M: Metric> {
    dim: usize,
    vectors: Vec<Vec<f32>>,
    metric: M,
}

impl<M: Metric> InMemoryStore<M> {
    /// Creates an empty store for vectors of dimension `dim`.
    pub fn new(dim: usize, metric: M) -> Self {
        Self {
            dim,
            vectors: Vec::new(),
            metric,
        }
    }
}

impl<M: Metric> VectorStore for InMemoryStore<M> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn len(&self) -> usize {
        self.vectors.len()
    }

    fn push(&mut self, v: Vec<f32>) -> PointId {
        let id = self.vectors.len();
        self.vectors.push(v);
        id
    }

    fn pop(&mut self) -> Option<Vec<f32>> {
        self.vectors.pop()
    }

    fn get(&self, id: PointId) -> Option<&Vec<f32>> {
        self.vectors.get(id)
    }

    fn dist(&self, a: PointId, b: PointId) -> Dist {
        self.metric.dist(&self.vectors[a], &self.vectors[b])
    }
}

#[derive(Debug)]
pub enum HnswError {
    DimensionMismatch { expected: usize, actual: usize },
}

impl std::fmt::Display for HnswError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HnswError::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for HnswError {}

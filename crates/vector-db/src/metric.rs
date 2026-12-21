#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Dist(f32);

impl Dist {
    pub fn new(d: f32) -> Self {
        if d.is_nan() {
            panic!("tried to build a NaN distance")
        } else {
            Self(d)
        }
    }
}

impl Eq for Dist {}

impl Ord for Dist {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap()
    }
}

pub trait Metric {
    fn dist(&self, a: &[f32], b: &[f32]) -> Dist;
}

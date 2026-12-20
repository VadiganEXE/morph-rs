//! Tensor identity, shape, and in-memory weight storage (for input/output only).
//! MORPH never persists these weight values — only positional tables.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorId {
    pub name: String,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
}

impl TensorId {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), layer: None, expert: None }
    }
    pub fn with_layer(mut self, layer: usize) -> Self {
        self.layer = Some(layer);
        self
    }
    pub fn with_expert(mut self, expert: usize) -> Self {
        self.expert = Some(expert);
        self
    }
}

impl fmt::Display for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)?;
        if let Some(l) = self.layer { write!(f, "@L{}", l)?; }
        if let Some(e) = self.expert { write!(f, "@E{}", e)?; }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    pub dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: Vec<usize>) -> Self { Self { dims } }
    pub fn numel(&self) -> usize { self.dims.iter().product() }
    pub fn rank(&self) -> usize { self.dims.len() }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub id: TensorId,
    pub shape: Shape,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(id: TensorId, shape: Shape, data: Vec<f32>) -> Self {
        assert_eq!(shape.numel(), data.len(), "shape/data length mismatch");
        Self { id, shape, data }
    }
    pub fn from_slice(id: TensorId, shape: Shape, data: &[f32]) -> Self {
        Self::new(id, shape, data.to_vec())
    }
    pub fn zeros(id: TensorId, shape: Shape) -> Self {
        let n = shape.numel();
        Self::new(id, shape, vec![0.0; n])
    }
}

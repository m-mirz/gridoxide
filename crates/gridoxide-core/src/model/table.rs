//! Equipment by id, in the order it was added.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Counts every change to any table of any model, so that two tables with the same revision hold
/// the same: also a table and its copy, until one of them changes.
static CHANGES: AtomicU64 = AtomicU64::new(1);

fn next_revision() -> u64 {
    CHANGES.fetch_add(1, Ordering::Relaxed)
}

/// Elements of one kind by id.
///
/// [`get_mut`](Self::get_mut) counts as a change, whatever is done with it: what is built from a
/// model is kept until its tables' revisions say otherwise.
#[derive(Clone, Debug)]
pub struct Table<T> {
    ids: Vec<String>,
    items: Vec<T>,
    index: HashMap<String, usize>,
    revision: u64,
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            items: Vec::new(),
            index: HashMap::new(),
            revision: 0,
        }
    }
}

impl<T> Table<T> {
    /// Adds an element, or replaces the one with this id and returns it.
    pub fn insert(&mut self, id: impl Into<String>, item: T) -> Option<T> {
        self.revision = next_revision();
        let id = id.into();
        if let Some(&at) = self.index.get(&id) {
            return Some(std::mem::replace(&mut self.items[at], item));
        }
        self.index.insert(id.clone(), self.items.len());
        self.ids.push(id);
        self.items.push(item);
        None
    }

    pub fn remove(&mut self, id: &str) -> Option<T> {
        let at = self.index.remove(id)?;
        self.revision = next_revision();
        self.ids.remove(at);
        for i in self.index.values_mut().filter(|i| **i > at) {
            *i -= 1;
        }
        Some(self.items.remove(at))
    }

    pub fn get(&self, id: &str) -> Option<&T> {
        self.index.get(id).map(|&at| &self.items[at])
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut T> {
        let &at = self.index.get(id)?;
        self.revision = next_revision();
        Some(&mut self.items[at])
    }

    /// Where the element is in the table's order.
    pub fn position(&self, id: &str) -> Option<usize> {
        self.index.get(id).copied()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.index.contains_key(id)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &T)> {
        self.ids.iter().map(String::as_str).zip(&self.items)
    }

    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Differs from every revision the table had before its last change.
    pub fn revision(&self) -> u64 {
        self.revision
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_keep_their_order_and_their_ids_when_one_is_removed() {
        let mut t = Table::default();
        for (id, v) in [("a", 1), ("b", 2), ("c", 3)] {
            assert_eq!(t.insert(id, v), None);
        }
        assert_eq!(t.remove("a"), Some(1));
        assert_eq!(t.remove("a"), None);
        assert_eq!(t.insert("c", 30), Some(3));
        assert_eq!(t.iter().collect::<Vec<_>>(), [("b", &2), ("c", &30)]);
        assert_eq!((t.position("c"), t.get("b")), (Some(1), Some(&2)));
    }

    #[test]
    fn a_copy_has_the_revision_until_either_changes() {
        let mut t = Table::default();
        t.insert("a", 1);
        let mut copy = t.clone();
        assert_eq!(t.revision(), copy.revision());
        *t.get_mut("a").unwrap() = 2;
        *copy.get_mut("a").unwrap() = 3;
        assert_ne!(t.revision(), copy.revision());
    }
}

//! Equipment by id, in the order it was added.

use std::collections::HashMap;
use std::sync::Arc;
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
    /// These are shared with a copy until either changes, and the ids also with a result that has a
    /// value for each.
    ids: Arc<Vec<String>>,
    items: Arc<Vec<T>>,
    index: Arc<HashMap<String, usize>>,
    revision: u64,
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Self {
            ids: Arc::default(),
            items: Arc::default(),
            index: Arc::default(),
            revision: 0,
        }
    }
}

impl<T: Clone> Table<T> {
    /// What `of` gives for each element of `like`, by the same ids and in the same order, without
    /// those it gives nothing for.
    pub(super) fn per<E>(like: &Table<E>, of: impl FnMut((usize, &E)) -> Option<T>) -> Self {
        let mut items: Vec<Option<T>> = like.items.iter().enumerate().map(of).collect();
        if items.iter().all(Option::is_some) {
            return Self {
                ids: like.ids.clone(),
                items: Arc::new(items.into_iter().flatten().collect()),
                index: like.index.clone(),
                revision: next_revision(),
            };
        }
        let mut table = Self::default();
        for (id, item) in like.ids.iter().zip(items.iter_mut()) {
            if let Some(item) = item.take() {
                table.insert(id, item);
            }
        }
        table
    }

    /// Adds an element, or replaces the one with this id and returns it.
    pub fn insert(&mut self, id: impl Into<String>, item: T) -> Option<T> {
        self.revision = next_revision();
        let id = id.into();
        if let Some(&at) = self.index.get(&id) {
            return Some(std::mem::replace(
                &mut Arc::make_mut(&mut self.items)[at],
                item,
            ));
        }
        Arc::make_mut(&mut self.index).insert(id.clone(), self.items.len());
        Arc::make_mut(&mut self.ids).push(id);
        Arc::make_mut(&mut self.items).push(item);
        None
    }

    pub fn remove(&mut self, id: &str) -> Option<T> {
        let &at = self.index.get(id)?;
        self.revision = next_revision();
        Arc::make_mut(&mut self.ids).remove(at);
        let index = Arc::make_mut(&mut self.index);
        index.remove(id);
        for i in index.values_mut().filter(|i| **i > at) {
            *i -= 1;
        }
        Some(Arc::make_mut(&mut self.items).remove(at))
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut T> {
        let &at = self.index.get(id)?;
        self.revision = next_revision();
        Some(&mut Arc::make_mut(&mut self.items)[at])
    }
}

impl<T> Table<T> {
    pub fn get(&self, id: &str) -> Option<&T> {
        self.index.get(id).map(|&at| &self.items[at])
    }

    /// Where the element is in the table's order.
    pub fn position(&self, id: &str) -> Option<usize> {
        self.index.get(id).copied()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.index.contains_key(id)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &T)> {
        self.ids.iter().map(String::as_str).zip(self.items.iter())
    }

    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    /// [`ids`](Self::ids), which stay as they are when the table changes.
    pub(super) fn shared_ids(&self) -> Arc<Vec<String>> {
        self.ids.clone()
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
    fn a_table_per_element_changes_apart_from_what_it_is_like() {
        let mut t = Table::default();
        for (id, v) in [("a", 1), ("b", 2), ("c", 3)] {
            t.insert(id, v);
        }
        let mut twice = Table::per(&t, |(at, v)| Some(at + 2 * v));
        assert!(twice.iter().eq([("a", &2), ("b", &5), ("c", &8)]));
        twice.remove("a");
        t.insert("d", 4);
        assert_eq!(t.ids(), ["a", "b", "c", "d"]);
        assert_eq!(twice.ids(), ["b", "c"]);
        assert_eq!((t.get("c"), twice.get("c")), (Some(&3), Some(&8)));
        let odd = Table::per(&t, |(_, v)| (v % 2 == 1).then_some(*v));
        assert!(odd.iter().eq([("a", &1), ("c", &3)]));
        assert_eq!(odd.position("c"), Some(1));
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

//! Keeps composer text in browser storage so a reload or a crashed tab never loses a draft.
//! The page makes the storage calls. This module decides what to write and when.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use serde::{Deserialize, Serialize};

pub const PREFIX: &str = "vf.draft:";
pub const MAX_BYTES: usize = 64 * 1024;
pub const MAX_ENTRIES: usize = 50;
pub const MAX_AGE_MS: u64 = 30 * 24 * 60 * 60 * 1000;
pub const IDLE_MS: u64 = 400;

/// The session uid (or the team key) and the branch.
pub type DraftKey = (String, String);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stored { pub t: String, pub at: u64 }

/// Storage changes for the page to apply in order: clear every draft key, remove, then set.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Writes { pub clear: bool, pub remove: Vec<String>, pub set: Vec<(String, Stored)> }

impl Writes {
    pub fn is_empty(&self) -> bool { !self.clear && self.remove.is_empty() && self.set.is_empty() }
}

pub fn storage_key((session, branch): &DraftKey) -> String { format!("{PREFIX}{session}:{branch}") }

fn digest(text: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

#[derive(Clone, Debug, Default)]
pub struct DraftStore {
    enabled: bool,
    signed_out: bool,
    /// Draft text at the last look, in key order.
    seen: BTreeMap<DraftKey, String>,
    /// What storage holds: write time and text digest.
    stored: BTreeMap<DraftKey, (u64, u64)>,
    /// Loaded drafts not yet compared with the last prompt of their branch.
    pub(crate) unchecked: BTreeSet<DraftKey>,
    due_ms: Option<u64>,
    queued: Writes,
}

impl DraftStore {
    /// Reads the stored `(key, value)` pairs, drops what is broken, too large or too old, keeps the
    /// newest entries and returns the drafts for the composer.
    pub fn load(&mut self, entries: Vec<(String, String)>, wall_ms: u64) -> Vec<(DraftKey, String)> {
        self.enabled = true;
        let mut kept = Vec::new();
        for (raw_key, raw) in entries {
            let key = raw_key.strip_prefix(PREFIX).and_then(|k| k.rsplit_once(':'));
            match (key, serde_json::from_str::<Stored>(&raw)) {
                (Some((s, b)), Ok(v)) if !s.is_empty() && !b.is_empty() && !v.t.is_empty() && v.t.len() <= MAX_BYTES
                    && wall_ms.saturating_sub(v.at) <= MAX_AGE_MS => kept.push(((s.to_owned(), b.to_owned()), v)),
                _ => self.queued.remove.push(raw_key),
            }
        }
        kept.sort_by(|a, b| b.1.at.cmp(&a.1.at));
        self.queued.remove.extend(kept.split_off(kept.len().min(MAX_ENTRIES)).iter().map(|(k, _)| storage_key(k)));
        for (key, v) in &kept {
            self.stored.insert(key.clone(), (v.at, digest(&v.t)));
            self.unchecked.insert(key.clone());
        }
        kept.into_iter().map(|(key, v)| (key, v.t)).collect()
    }

    /// Notes the current drafts. A change restarts the idle timer.
    pub fn observe<'a>(&mut self, drafts: impl Iterator<Item = (&'a DraftKey, &'a str)> + Clone, now_ms: u64) {
        let same = self.seen.len() == drafts.clone().count()
            && self.seen.iter().zip(drafts.clone()).all(|((a, s), (b, t))| a == b && s == t);
        if self.enabled && !same {
            self.seen = drafts.map(|(k, t)| (k.clone(), t.to_owned())).collect();
            self.due_ms = Some(now_ms.saturating_add(IDLE_MS));
        }
    }

    /// Asks for a write on the next look, after a confirmed send or a session switch.
    pub fn poke(&mut self, now_ms: u64) {
        if self.enabled {
            self.due_ms = Some(self.due_ms.map_or(now_ms, |due| due.min(now_ms)));
        }
    }

    pub fn next_timer_ms(&self, now_ms: u64) -> Option<u64> { self.due_ms.map(|due| due.saturating_sub(now_ms).max(1)) }

    /// Returns the due writes, or all of them with `force`. An empty draft whose send the server
    /// has not confirmed (`held`) keeps its stored text.
    pub fn take(&mut self, force: bool, now_ms: u64, wall_ms: u64, held: impl Fn(&DraftKey) -> bool) -> Writes {
        let mut out = std::mem::take(&mut self.queued);
        if !self.enabled || !(force || self.due_ms.is_some_and(|due| due <= now_ms)) {
            return out;
        }
        self.due_ms = None;
        let keys: BTreeSet<DraftKey> = self.seen.keys().chain(self.stored.keys()).cloned().collect();
        for key in keys {
            let text = self.seen.get(&key).map_or("", String::as_str);
            let sum = digest(text);
            if text.is_empty() || text.len() > MAX_BYTES {
                if !(text.is_empty() && held(&key)) && self.stored.remove(&key).is_some() {
                    out.remove.push(storage_key(&key));
                }
            } else if self.stored.get(&key).is_none_or(|(_, d)| *d != sum) {
                self.stored.insert(key.clone(), (wall_ms, sum));
                out.set.push((storage_key(&key), Stored { t: text.to_owned(), at: wall_ms }));
            }
        }
        while self.stored.len() > MAX_ENTRIES {
            let oldest = self.oldest("", false).remove(0);
            out.set.retain(|(k, _)| *k != oldest);
            out.remove.push(oldest);
        }
        out
    }

    /// Forgets the oldest stored entries other than `except`, one or (`half`) half of them, and
    /// returns their storage keys. A full storage takes half before the page tries once more.
    pub fn oldest(&mut self, except: &str, half: bool) -> Vec<String> {
        let mut entries: Vec<(u64, DraftKey)> = self.stored.iter().map(|(k, (at, _))| (*at, k.clone()))
            .filter(|(_, k)| storage_key(k) != except).collect();
        entries.sort();
        let n = if half { entries.len().div_ceil(2) } else { 1 };
        entries.into_iter().take(n).map(|(_, k)| { self.stored.remove(&k); storage_key(&k) }).collect()
    }

    /// Sign out: removes every stored draft and stops writing until the next snapshot.
    pub fn clear(&mut self) { *self = Self { signed_out: true, queued: Writes { clear: true, ..Writes::default() }, ..Self::default() }; }

    /// A snapshot after sign out: writes again.
    pub fn signed_in(&mut self) { self.enabled |= std::mem::take(&mut self.signed_out); }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: u64 = 24 * 60 * 60 * 1000;

    fn key(s: &str, b: &str) -> DraftKey {
        (s.to_owned(), b.to_owned())
    }

    fn value(t: &str, at: u64) -> String {
        serde_json::to_string(&Stored { t: t.to_owned(), at }).unwrap_or_default()
    }

    fn look(store: &mut DraftStore, drafts: &[(DraftKey, &str)], now: u64) {
        store.observe(drafts.iter().map(|(k, t)| (k, *t)), now);
    }

    #[test]
    fn load_drops_broken_old_and_oversized_entries_and_keeps_the_newest_fifty() {
        let now = 40 * DAY;
        let mut entries = vec![
            ("vf.draft:s1:main".to_owned(), "not json".to_owned()),
            ("vf.draft:s2:main".to_owned(), value("stale", now - 31 * DAY)),
            ("vf.draft:s3:main".to_owned(), value(&"x".repeat(MAX_BYTES + 1), now)),
            ("vf.draft:team:7:main".to_owned(), value("team text", now - 29 * DAY)),
        ];
        entries.extend((0..MAX_ENTRIES).map(|i| (format!("vf.draft:n{i}:b"), value("n", now - 1000 + i as u64))));
        let mut store = DraftStore::default();
        let loaded = store.load(entries, now);
        assert_eq!(loaded.len(), MAX_ENTRIES);
        assert!(!loaded.iter().any(|(k, _)| *k == key("team:7", "main")), "the oldest kept entry is the 51st");
        let writes = store.take(false, 0, now, |_| false);
        assert_eq!(
            writes.remove,
            ["vf.draft:s1:main", "vf.draft:s2:main", "vf.draft:s3:main", "vf.draft:team:7:main"]
        );
        assert!(writes.set.is_empty() && !writes.clear);
        assert!(store.unchecked.contains(&key("n0", "b")));
    }

    #[test]
    fn writes_wait_for_typing_to_stop_and_skip_unchanged_text() {
        let mut store = DraftStore::default();
        store.load(Vec::new(), 1_000);
        let k = key("s1", "main");
        look(&mut store, &[(k.clone(), "hel")], 0);
        look(&mut store, &[(k.clone(), "hello")], 300);
        assert_eq!(store.next_timer_ms(300), Some(IDLE_MS));
        assert!(store.take(false, 699, 5_000, |_| false).is_empty(), "the idle timer restarts on each change");
        let writes = store.take(false, 700, 5_000, |_| false);
        assert_eq!(writes.set, [("vf.draft:s1:main".to_owned(), Stored { t: "hello".to_owned(), at: 5_000 })]);
        assert_eq!(store.next_timer_ms(700), None, "no timer once written");
        look(&mut store, &[(k.clone(), "hello")], 800);
        assert!(store.take(true, 800, 6_000, |_| false).is_empty(), "unchanged text is not written again");
        let big = "y".repeat(MAX_BYTES + 1);
        look(&mut store, &[(k, &big)], 900);
        assert_eq!(store.take(true, 900, 7_000, |_| false).remove, ["vf.draft:s1:main"], "an oversized draft is not kept");
    }

    #[test]
    fn an_empty_draft_keeps_its_stored_text_until_the_send_is_confirmed() {
        let mut store = DraftStore::default();
        let k = key("s1", "main");
        store.load(vec![("vf.draft:s1:main".to_owned(), value("question", 10))], 20);
        look(&mut store, &[(k.clone(), "")], 0);
        assert!(store.take(true, 0, 30, |_| true).is_empty(), "a send in flight keeps the stored text");
        store.poke(5);
        assert_eq!(store.take(false, 5, 40, |_| false).remove, ["vf.draft:s1:main"]);
    }

    #[test]
    fn the_fifty_first_draft_drops_the_oldest_and_a_full_storage_drops_the_oldest_half() {
        let mut store = DraftStore::default();
        store.load(Vec::new(), 0);
        let keys: Vec<DraftKey> = (0..=MAX_ENTRIES).map(|i| key(&format!("s{i}"), "main")).collect();
        for (i, k) in keys.iter().enumerate() {
            // Earlier drafts leave the look empty and held, so they stay stored.
            look(&mut store, &[(k.clone(), "text")], 0);
            let writes = store.take(true, 0, i as u64, |_| true);
            if i == MAX_ENTRIES {
                assert_eq!(writes.remove, ["vf.draft:s0:main"]);
            }
        }
        assert_eq!(store.stored.len(), MAX_ENTRIES);
        let victims = store.oldest("vf.draft:s50:main", true);
        assert_eq!(victims.len(), 25);
        assert_eq!(victims.first().map(String::as_str), Some("vf.draft:s1:main"));
        assert!(!victims.contains(&"vf.draft:s50:main".to_owned()));
        assert_eq!(store.stored.len(), 25);
    }

    #[test]
    fn sign_out_clears_every_draft_key_and_stops_writing() {
        let mut store = DraftStore::default();
        store.load(vec![("vf.draft:s1:main".to_owned(), value("a", 1))], 1);
        store.take(true, 0, 1, |_| false);
        store.clear();
        let writes = store.take(true, 0, 2, |_| false);
        assert!(writes.clear && writes.set.is_empty());
        look(&mut store, &[(key("s1", "main"), "typed after")], 0);
        assert!(store.take(true, 0, 3, |_| false).is_empty());
    }
}

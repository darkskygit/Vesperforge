use std::collections::BTreeSet;

use serde_json::Value;

pub(crate) struct ActuateDomains {
    pub domains: BTreeSet<String>,
    pub ambiguous: bool,
}

pub(crate) fn extract_actuate_domains(args: &Value) -> ActuateDomains {
    let mut result = ActuateDomains { domains: BTreeSet::new(), ambiguous: !args.is_object() || ["target", "service_data"].iter().any(|key| args.get(key).is_some_and(|v| !v.is_object())) };
    let mut explicit = BTreeSet::new();
    for (source, entity) in [
        (args.get("domain"), false),
        (args.get("entity_id"), true),
        (args.pointer("/target/entity_id"), true),
        (args.pointer("/service_data/entity_id"), true),
    ] {
        let Some(source) = source else { continue };
        let values = source.as_array().map(Vec::as_slice).unwrap_or(std::slice::from_ref(source));
        result.ambiguous |= values.is_empty();
        for value in values {
            let domain = value.as_str().and_then(|value| {
                if entity {
                    value.split_once('.').filter(|(_, id)| !id.trim().is_empty()).map(|(domain, _)| domain)
                } else {
                    Some(value)
                }
            }).filter(|domain| !domain.is_empty() && domain.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'));
            if let Some(domain) = domain {
                result.domains.insert(domain.to_owned());
                if !entity { explicit.insert(domain.to_owned()); }
            } else {
                result.ambiguous = true;
            }
        }
    }
    result.ambiguous |= !explicit.is_empty() && result.domains != explicit;
    result
}

impl ActuateDomains {
    pub fn reason(&self, confirm: &[String]) -> Option<String> {
        if confirm.is_empty() {
            return None;
        }
        if self.ambiguous || self.domains.is_empty() {
            return Some("target domain could not be verified, always asks".into());
        }
        let hits = self.domains.iter().filter(|d| confirm.contains(d)).cloned().collect::<Vec<_>>();
        match hits.as_slice() {
            [] => None,
            [domain] => Some(format!("{domain} always asks")),
            _ => Some(format!("{} always ask", hits.join(", "))),
        }
    }

    pub fn single(&self) -> Option<&str> {
        (!self.ambiguous && self.domains.len() == 1).then(|| self.domains.first().unwrap().as_str())
    }
}

use llm_adapter::core::CoreUsage;

/// Subtracts the cache counts from a merged provider prompt total exactly once.
pub(crate) fn uncached_prompt_tokens(usage: &CoreUsage) -> Option<u64> {
    // The adapter uses zero for an unreported prompt total.
    (usage.prompt_tokens != 0).then(|| {
        u64::from(usage.prompt_tokens)
            .saturating_sub(u64::from(usage.cached_tokens.unwrap_or_default()))
            .saturating_sub(u64::from(usage.cache_write_tokens.unwrap_or_default()))
    })
}

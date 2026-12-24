/// Read-only member detail view mutation guard.
pub struct MemberView;

impl MemberView {
    /// Returns true if `action` would mutate a member session or trigger a write command,
    /// which is strictly forbidden in the read-only member detail view.
    pub fn is_blocked_action(action: &str) -> bool {
        action.starts_with("composer:")
            || action.starts_with("approval:")
            || action.starts_with("dialog:")
            || action.starts_with("rollback:")
            || action.starts_with("sandbox:")
            || action.starts_with("session:")
            || action == "palette:run"
            || action == "turn:rewind"
            || action.starts_with("nav:")
            || action == "branch:prev_sibling"
            || action == "branch:next_sibling"
            || action == "error:edit_prompt"
            || action == "error:retry"
            || action == "error:remove_image"
            || action == "error:remove_image_retry"
            || action == "card:adopt"
            || action == "card:run_here"
            || action == "card:grant"
            || action == "card:retry"
            || action == "ring0:sign_out"
    }
}

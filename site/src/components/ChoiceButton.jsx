const ARROWS = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };

export function ChoiceButton({
  index, count, selected, onSelect, role = "radio", homeEnd = true, children, ...props
}) {
  const tab = role === "tab";
  const active = index === selected;
  const selection = tab ? { "aria-selected": active } : { "aria-checked": active };

  function navigate(event) {
    const step = ARROWS[event.key];
    let target;
    if (step && (!tab || event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      target = (index + step + count) % count;
    } else if (homeEnd && event.key === "Home") {
      target = 0;
    } else if (homeEnd && event.key === "End") {
      target = count - 1;
    } else {
      return;
    }
    event.preventDefault();
    const next = event.currentTarget.parentElement.children[target];
    next.focus();
    if (tab) next.scrollIntoView({ block: "nearest", inline: "nearest" });
    onSelect(target);
  }

  return (
    <button
      type="button"
      role={role}
      {...props}
      {...selection}
      tabIndex={active ? undefined : -1}
      onKeyDown={navigate}
      onClick={(event) => {
        onSelect(index);
        if (tab) event.currentTarget.scrollIntoView({ block: "nearest", inline: "nearest" });
      }}
    >
      {children}
    </button>
  );
}

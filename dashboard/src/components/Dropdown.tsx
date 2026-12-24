import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";

export interface DropdownOption<V> { value: V; label: string }

/**
 * Select-only combobox. A native select on macOS lays its list over the button so that the chosen
 * item stays in place; this one always opens downward from the button's lower edge.
 * Focus stays on the button (set by hand, because Safari does not focus a clicked button), so the arrow keys, Home, End, typing, Enter, Tab and Escape all work.
 */
export function Dropdown<V extends string | number>({ labelledBy, label, value, options, onChange, disabled = false, placeholder = "" }: {
  labelledBy?: string; label?: string; value: V | null; options: readonly DropdownOption<V>[];
  onChange: (value: V) => void; disabled?: boolean; placeholder?: string;
}) {
  const id = useId();
  const box = useRef<HTMLDivElement>(null), list = useRef<HTMLUListElement>(null);
  const typed = useRef({ text: "", at: 0 });
  const chosen = options.findIndex((option) => option.value === value);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const show = () => { if (disabled || !options.length) return; setActive(Math.max(0, chosen)); setOpen(true); };
  const pick = (index: number) => {
    setOpen(false);
    const option = options[index];
    if (option && option.value !== value) onChange(option.value);
  };

  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => { if (!box.current?.contains(event.target as Node)) setOpen(false); };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);
  useLayoutEffect(() => {
    const node = list.current;
    if (!open || !node || !box.current) return;
    // Use the room below the button, and move left only as far as the window edge requires.
    const frame = box.current.getBoundingClientRect(), root = document.documentElement;
    node.style.maxHeight = `${Math.min(340, Math.max(168, root.clientHeight - frame.bottom - 14))}px`;
    node.style.left = `${Math.min(0, root.clientWidth - 8 - frame.left - node.offsetWidth)}px`;
  }, [open]);
  useLayoutEffect(() => {
    // Scroll inside the list only. scrollIntoView would also move the page.
    const node = list.current, item = node?.children[active] as HTMLElement | undefined;
    if (!open || !node || !item) return;
    if (item.offsetTop < node.scrollTop) node.scrollTop = item.offsetTop;
    else if (item.offsetTop + item.offsetHeight > node.scrollTop + node.clientHeight) node.scrollTop = item.offsetTop + item.offsetHeight - node.clientHeight;
  }, [open, active]);

  const search = (key: string) => {
    const now = Date.now(), text = (now - typed.current.at < 700 ? typed.current.text : "") + key.toLowerCase();
    typed.current = { text, at: now };
    const labels = options.map((option) => option.label.toLowerCase());
    const found = labels.findIndex((item) => item.startsWith(text));
    return found >= 0 ? found : labels.findIndex((item) => item.includes(text));
  };
  const keys = (event: KeyboardEvent) => {
    const last = options.length - 1;
    const move = { ArrowDown: active + 1, ArrowUp: active - 1, PageDown: active + 10, PageUp: active - 10, Home: 0, End: last }[event.key];
    if (move !== undefined) {
      event.preventDefault();
      if (open) setActive(Math.max(0, Math.min(last, move))); else show();
    } else if (event.key === "Enter" || (event.key === " " && Date.now() - typed.current.at > 700)) {
      event.preventDefault();
      if (open) pick(active); else show();
    } else if (event.key === "Escape" && open) {
      event.preventDefault();
      setOpen(false);
    } else if (event.key === "Tab" && open) pick(active);
    else if (event.key.length === 1 && !event.metaKey && !event.ctrlKey && !event.altKey) {
      event.preventDefault();
      const found = search(event.key);
      if (!open) show();
      if (found >= 0) setActive(found);
    }
  };
  return (
    <div className="dropdown" ref={box}>
      <button type="button" role="combobox" aria-haspopup="listbox" aria-expanded={open} aria-controls={`${id}-list`} disabled={disabled}
        aria-labelledby={labelledBy} aria-label={label} aria-activedescendant={open ? `${id}-${active}` : undefined} data-value={value ?? ""}
        onClick={(event) => { event.currentTarget.focus(); if (open) setOpen(false); else show(); }} onKeyDown={keys} onBlur={() => setOpen(false)}>
        <span>{options[chosen]?.label ?? placeholder}</span>
        <svg width="10" height="6" aria-hidden="true"><path d="M0 0h10L5 6Z" fill="currentColor" /></svg>
      </button>
      {open && (
        <ul ref={list} id={`${id}-list`} role="listbox" aria-labelledby={labelledBy} aria-label={label}
          onPointerDown={(event) => event.preventDefault()} onMouseDown={(event) => event.preventDefault()}>
          {options.map((option, i) => (
            <li key={String(option.value)} id={`${id}-${i}`} role="option" aria-selected={i === chosen} className={i === active ? "active" : undefined}
              onPointerMove={() => setActive(i)} onClick={() => pick(i)}>{option.label}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

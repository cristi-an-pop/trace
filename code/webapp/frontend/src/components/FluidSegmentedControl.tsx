import React from "react";
import { motion } from "motion/react";
import { SPRING_SNAPPY } from "@/lib/fluid";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  hint?: string;
}

export function FluidSegmentedControl<T extends string>({
  name,
  options,
  value,
  onChange,
  ariaLabel,
  size = "md",
}: {
  name: string;
  options: SegmentOption<T>[];
  value: T;
  onChange: (next: T) => void;
  ariaLabel: string;
  size?: "sm" | "md";
}) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className="inline-flex flex-wrap items-center gap-0.5 rounded-xl border border-[var(--border-subtle)] bg-black/[0.045] p-0.5 dark:bg-white/[0.06]"
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            title={opt.hint}
            onClick={() => onChange(opt.value)}
            className={[
              "pressable relative rounded-[10px] font-medium transition-colors",
              size === "sm" ? "px-2.5 py-1 text-xs" : "px-3 py-1.5 text-xs sm:text-sm",
              active ? "text-[var(--fg-primary)]" : "text-[var(--fg-secondary)] hover:text-[var(--fg-primary)]",
            ].join(" ")}
          >
            {active ? (
              <motion.span
                layoutId={`seg-${name}`}
                transition={SPRING_SNAPPY}
                className="absolute inset-0 rounded-[10px] bg-[var(--bg-elevated)] shadow-sm ring-1 ring-black/[0.06] dark:ring-white/[0.10]"
                aria-hidden="true"
              />
            ) : null}
            <span className="relative z-10 whitespace-nowrap">{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}

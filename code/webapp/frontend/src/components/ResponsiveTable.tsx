import React from "react";

export interface TableColumn<T> {
  key: string;
  label: string;
  align?: "left" | "right";
  render: (row: T) => React.ReactNode;
}

export function ResponsiveTable<T>({
  caption,
  columns,
  rows,
  rowKey,
  onRowClick,
  stackMobile = true,
}: {
  caption: string;
  columns: TableColumn<T>[];
  rows: T[];
  rowKey: (row: T) => string;
  onRowClick?: (row: T) => void;
  stackMobile?: boolean;
}) {
  const captionId = React.useId();

  return (
    <div
      tabIndex={0}
      role="region"
      aria-labelledby={captionId}
      className={`table-wrapper rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] ${
        stackMobile ? "stack-mobile" : ""
      }`}
    >
      <table className="text-left text-xs sm:text-sm">
        <caption id={captionId} className="sr-only">
          {caption}
        </caption>
        <thead>
          <tr className="border-b border-[var(--border-subtle)] text-[11px] uppercase tracking-wider text-[var(--fg-secondary)]">
            {columns.map((col) => (
              <th
                key={col.key}
                scope="col"
                className={`px-3.5 py-2.5 font-semibold ${col.align === "right" ? "text-right" : "text-left"}`}
              >
                {col.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)]">
          {rows.map((row) => (
            <tr
              key={rowKey(row)}
              onClick={onRowClick ? () => onRowClick(row) : undefined}
              className={
                onRowClick
                  ? "cursor-pointer transition-colors hover:bg-black/[0.03] dark:hover:bg-white/[0.04]"
                  : undefined
              }
            >
              {columns.map((col, idx) =>
                idx === 0 ? (
                  <th
                    key={col.key}
                    scope="row"
                    className={`px-3.5 py-2.5 font-medium text-[var(--fg-primary)] ${
                      col.align === "right" ? "text-right num-tabular" : "text-left"
                    }`}
                  >
                    {col.render(row)}
                  </th>
                ) : (
                  <td
                    key={col.key}
                    data-label={col.label}
                    className={`px-3.5 py-2.5 text-[var(--fg-secondary)] ${
                      col.align === "right" ? "text-right num-tabular" : "text-left"
                    }`}
                  >
                    {col.render(row)}
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

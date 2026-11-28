import React from "react";
import { ChevronDown } from "lucide-react";

export interface SelectProps extends React.SelectHTMLAttributes<HTMLSelectElement> {
  wrapperClassName?: string;
}

export const Select = React.forwardRef<HTMLSelectElement, SelectProps>(
  function Select({ wrapperClassName = "", className = "", children, ...rest }, ref) {
    return (
      <div className={`relative ${wrapperClassName}`}>
        <select
          ref={ref}
          className={[
            "field-input appearance-none w-full pr-9 truncate cursor-pointer",
            className,
          ]
            .filter(Boolean)
            .join(" ")}
          {...rest}
        >
          {children}
        </select>
        <ChevronDown
          strokeWidth={1.5}
          aria-hidden="true"
          className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[var(--color-text-secondary)]"
        />
      </div>
    );
  }
);

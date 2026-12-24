"use client";

import React from "react";
import { TreatmentType } from "@/lib/types";
import { Check } from "lucide-react";

interface TreatmentTabsProps {
  active: TreatmentType;
  cachedTreatments: Partial<Record<TreatmentType, boolean>>;
  isLoading: boolean;
  onSelect: (treatment: TreatmentType) => void;
}

const ITEMS: { id: TreatmentType; label: string; code: string }[] = [
  { id: "whitening", label: "Whitening", code: "01" },
  { id: "aligners", label: "Aligners", code: "02" },
  { id: "veneers", label: "Veneers", code: "03" },
];

export default function TreatmentTabs({
  active,
  cachedTreatments,
  isLoading,
  onSelect,
}: TreatmentTabsProps) {
  return (
    <div className="inline-flex items-center gap-1.5 rounded-full bg-[#F4F7FB] p-1.5 ring-1 ring-[#0A1020]/6">
      {ITEMS.map((item) => {
        const isSelected = active === item.id;
        const isCached = Boolean(cachedTreatments[item.id]);

        return (
          <button
            key={item.id}
            type="button"
            disabled={isLoading}
            onClick={() => onSelect(item.id)}
            className={`inline-flex items-center gap-2 rounded-full py-2 pl-3 pr-5 text-[14px] font-medium transition ${
              isSelected
                ? "bg-[#2347E8] text-white shadow-[0_6px_16px_rgba(35,71,232,0.25)]"
                : "bg-transparent text-[#566174] hover:bg-white hover:text-[#0A1020]"
            } disabled:opacity-50`}
          >
            <span
              className={`font-mono-fact flex h-5 w-5 items-center justify-center rounded-full text-[11px] ${
                isSelected
                  ? "bg-white/20 text-white"
                  : isCached
                    ? "bg-[#2347E8]/12 text-[#2347E8]"
                    : "bg-[#EDF1F6] text-[#566174]"
              }`}
            >
              {isCached && !isSelected ? (
                <Check className="h-3 w-3 stroke-[2.5]" />
              ) : (
                item.code
              )}
            </span>
            <span>{item.label}</span>
          </button>
        );
      })}
    </div>
  );
}

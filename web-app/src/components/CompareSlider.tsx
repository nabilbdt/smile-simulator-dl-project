"use client";

import React, { useRef, useState } from "react";
import { MoveHorizontal } from "lucide-react";

interface CompareSliderProps {
  beforeUrl: string;
  afterUrl: string;
  maskDebugUrl?: string | null;
  treatmentLabel: string;
  latencyMs?: number;
  backendUsed?: string;
}

export default function CompareSlider({
  beforeUrl,
  afterUrl,
  treatmentLabel,
}: CompareSliderProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [position, setPosition] = useState(50);

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(Math.max(2, Math.min(98, pct)));
  };

  return (
    <div className="flex h-full min-h-0 w-full items-center justify-center">
      <div
        ref={containerRef}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (e.buttons === 1) {
            updateFromClientX(e.clientX);
          }
        }}
        className="relative inline-flex max-h-[calc(100dvh-135px)] max-w-full select-none overflow-hidden rounded-[26px] bg-[#0A1020] shadow-[0_22px_55px_rgba(10,16,32,0.14)] ring-4 ring-[#F4F7FB] touch-none"
      >
        {/* Base Simulated After Image — dictates exact wrapper box size */}
        <img
          src={afterUrl}
          alt={`Simulated ${treatmentLabel}`}
          draggable={false}
          className="block max-h-[calc(100dvh-135px)] w-auto max-w-full object-contain"
        />

        {/* Clipped Original Before Image */}
        <img
          src={beforeUrl}
          alt="Original portrait"
          draggable={false}
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
          className="pointer-events-none absolute inset-0 h-full w-full object-contain"
        />

        {/* Minimal Before / After Corner Tags */}
        <span className="font-mono-fact pointer-events-none absolute left-4 top-4 rounded-full bg-white/92 px-3.5 py-1 text-[11px] uppercase text-[#0A1020] shadow-xs backdrop-blur">
          Before
        </span>
        <span className="font-mono-fact pointer-events-none absolute right-4 top-4 rounded-full bg-[#2347E8] px-3.5 py-1 text-[11px] uppercase text-white shadow-xs">
          {treatmentLabel}
        </span>

        {/* Draggable Handle */}
        <div
          style={{ left: `${position}%` }}
          className="pointer-events-none absolute inset-y-0 -ml-px w-[2px] bg-white shadow-[0_0_12px_rgba(10,16,32,0.35)]"
        >
          <div className="absolute top-1/2 -left-5 -mt-5 flex h-10 w-10 items-center justify-center rounded-full bg-white text-[#2347E8] shadow-lg ring-2 ring-[#2347E8]/25">
            <MoveHorizontal className="h-4 w-4" />
          </div>
        </div>
      </div>
    </div>
  );
}

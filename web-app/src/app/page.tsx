"use client";

import React from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";

function ToothGlyph({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      <path d="M7.5 4.5c-2.2 0-3.8 1.8-3.5 4.3.3 2.3 1.3 4.2 1.8 6.8.4 2.1 1.1 3.9 2.3 3.9 1.1 0 1.6-1.8 2.3-3.4.4-.9.9-1.4 1.6-1.4s1.2.5 1.6 1.4c.7 1.6 1.2 3.4 2.3 3.4 1.2 0 1.9-1.8 2.3-3.9.5-2.6 1.5-4.5 1.8-6.8.3-2.5-1.3-4.3-3.5-4.3-1.6 0-2.9.9-4.5.9s-2.9-.9-4.5-.9Z" />
    </svg>
  );
}

function FourPointStar({ className = "h-3 w-3" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" className={className}>
      <path d="M12 1L14.6 9.4L23 12L14.6 14.6L12 23L9.4 14.6L1 12L9.4 9.4L12 1Z" />
    </svg>
  );
}

export default function HomePage() {
  return (
    <div className="h-dvh w-screen overflow-hidden bg-[#EDF1F6] p-3 sm:p-5">
      <main className="relative mx-auto flex h-full w-full max-w-[1440px] flex-col justify-between overflow-hidden rounded-[32px] border border-white bg-gradient-to-b from-[#FFFFFF] via-[#FFFFFF] to-[#E8EEF9] px-7 py-7 shadow-[0_14px_45px_rgba(10,16,32,0.04)] sm:px-12 sm:py-10">
        {/* Right Side (Above the Tooth, Never Behind It): Brand Name "SIMLEY" */}
        <div className="flex w-full justify-end">
          <span className="select-none text-[clamp(2rem,4.2vw,3.8rem)] font-bold leading-none tracking-[-0.04em] text-[#2347E8]">
            SIMLEY
          </span>
        </div>

        {/* Exact Middle: 3D Glossy Porcelain Tooth Unobstructed */}
        <div className="pointer-events-none my-auto flex flex-col items-center justify-center">
          <div className="animate-tooth-float relative flex items-center justify-center">
            <img
              src="/tooth-3d.png"
              alt="SIMLEY 3D porcelain tooth"
              className="h-[230px] w-[230px] object-contain drop-shadow-[0_22px_28px_rgba(10,16,32,0.12)] sm:h-[310px] sm:w-[310px] lg:h-[360px] lg:w-[360px]"
            />
            <FourPointStar className="absolute left-[38%] top-[34%] h-2.5 w-2.5 text-[#2347E8]" />
            <FourPointStar className="absolute left-[29%] top-[49%] h-2 w-2 text-[#2347E8]" />
            <FourPointStar className="absolute right-[26%] top-[46%] h-2.5 w-2.5 text-[#2347E8]" />
          </div>
          <div className="-mt-2 h-3.5 w-44 rounded-full bg-[#0A1020]/10 blur-md sm:w-56" />
        </div>

        {/* Bottom-Left: ONLY the Title and the CTA Button */}
        <div className="flex flex-col items-start">
          <h1 className="text-[28px] font-medium leading-[1.08] tracking-[-0.03em] text-[#0A1020] sm:text-[38px]">
            Brilliant smiles,
            <br />
            gently made.
          </h1>

          <Link
            href="/s/bright-smile-dental"
            className="group mt-5 inline-flex items-center gap-3 rounded-full bg-[#2347E8] py-1.5 pl-1.5 pr-6 text-[14px] font-medium text-white shadow-[0_10px_26px_rgba(35,71,232,0.32)] transition hover:-translate-y-0.5 hover:bg-[#1B3AC7]"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-full bg-white text-[#2347E8]">
              <ToothGlyph className="h-4 w-4" />
            </span>
            <span>Try Smile Simulator</span>
            <ArrowRight className="h-4 w-4 transition group-hover:translate-x-0.5" />
          </Link>
        </div>
      </main>
    </div>
  );
}

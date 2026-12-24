"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ArrowRight } from "lucide-react";

export function ToothGlyph({ className = "h-4 w-4" }: { className?: string }) {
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

export default function IvoraHeader() {
  const pathname = usePathname();

  const navItems = [
    { label: "About", href: "/" },
    { label: "Treatments", href: "/s/bright-smile-dental" },
    { label: "Technology", href: "/s/bright-smile-dental" },
    { label: "Results", href: "/dashboard" },
    { label: "Widget", href: "/embed-demo.html" },
  ];

  return (
    <header className="mx-auto flex w-full max-w-[1380px] items-center justify-between px-2 py-2.5 sm:px-5">
      {/* Left: Brilliant Blue (#2347E8) Rounded Square + Ivora Dental in Navy Night (#0A1020) */}
      <Link href="/" className="flex items-center gap-2.5">
        <span className="flex h-9 w-9 items-center justify-center rounded-[11px] bg-[#2347E8] text-white shadow-[0_6px_16px_rgba(35,71,232,0.28)]">
          <ToothGlyph className="h-4 w-4" />
        </span>
        <span className="text-[15.5px] font-semibold tracking-[-0.02em] text-[#0A1020]">
          Ivora Dental
        </span>
      </Link>

      {/* Center: Clean Switzer Medium Nav Links */}
      <nav className="hidden items-center gap-7 md:flex">
        {navItems.map((item) => {
          const isActive =
            item.href === "/"
              ? pathname === "/"
              : pathname?.startsWith(item.href);
          return (
            <Link
              key={item.label}
              href={item.href}
              className={`text-[13.5px] font-medium transition ${
                isActive
                  ? "text-[#0A1020]"
                  : "text-[#566174] hover:text-[#2347E8]"
              }`}
            >
              {item.label}
            </Link>
          );
        })}
      </nav>

      {/* Right: White Pill with Navy Night (#0A1020) Circle Icon -> Clear Simulator CTA */}
      <Link
        href="/s/bright-smile-dental"
        className="group inline-flex items-center gap-2.5 rounded-full bg-white py-1.5 pl-1.5 pr-4 text-[13px] font-medium text-[#0A1020] shadow-[0_4px_16px_rgba(10,16,32,0.06)] transition hover:-translate-y-0.5 hover:shadow-[0_8px_22px_rgba(35,71,232,0.14)]"
      >
        <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[#0A1020] text-[#F4F7FB] transition group-hover:bg-[#2347E8]">
          <ToothGlyph className="h-3.5 w-3.5" />
        </span>
        <span>Try Simulator</span>
        <ArrowRight className="h-3.5 w-3.5 text-[#2347E8] transition group-hover:translate-x-0.5" />
      </Link>
    </header>
  );
}

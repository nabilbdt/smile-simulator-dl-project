"use client";

import React, { useState } from "react";
import { QRCodeSVG } from "qrcode.react";
import { ArrowUpRight, Check, Copy } from "lucide-react";

interface QRPosterCardProps {
  clinicName: string;
  clinicSlug: string;
  appBaseUrl: string;
}

export default function QRPosterCard({
  clinicName,
  clinicSlug,
  appBaseUrl,
}: QRPosterCardProps) {
  const [copied, setCopied] = useState(false);
  const simulatorUrl = `${appBaseUrl.replace(/\/$/, "")}/s/${clinicSlug}`;

  const copyLink = async () => {
    await navigator.clipboard.writeText(simulatorUrl);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="rounded-[26px] bg-[#F4F7FB] p-6 ring-1 ring-[#0A1020]/6">
      <div className="flex items-center justify-between">
        <span className="font-mono-fact text-[11px] uppercase tracking-[0.04em] text-[#566174]">
          Chairside Patient QR
        </span>
        <a
          href={`/s/${clinicSlug}`}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 text-[12.5px] font-medium text-[#2347E8] hover:underline"
        >
          Open <ArrowUpRight className="h-3.5 w-3.5" />
        </a>
      </div>

      <div className="mt-4 flex flex-col items-center rounded-[22px] bg-white p-5 text-center shadow-[0_4px_16px_rgba(10,16,32,0.04)]">
        <span className="font-mono-fact mb-3 rounded-full bg-[#EDF1F6] px-3 py-1 text-[11px] text-[#0A1020]">
          {clinicName}
        </span>
        <div className="rounded-2xl bg-white p-2.5 ring-1 ring-[#EDF1F6]">
          <QRCodeSVG
            value={simulatorUrl}
            size={152}
            fgColor="#0A1020"
            bgColor="#ffffff"
            level="M"
          />
        </div>
        <p className="font-mono-fact mt-3 text-[10.5px] text-[#566174] break-all">
          {simulatorUrl}
        </p>
      </div>

      <button
        type="button"
        onClick={copyLink}
        className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#0A1020] px-4 py-2.5 text-[12.5px] font-medium text-[#F4F7FB] transition hover:bg-[#2347E8]"
      >
        {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
        <span>{copied ? "Copied Link" : "Copy Patient URL"}</span>
      </button>
    </div>
  );
}

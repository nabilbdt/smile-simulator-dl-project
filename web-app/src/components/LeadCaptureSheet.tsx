"use client";

import React, { useState } from "react";
import { TreatmentType } from "@/lib/types";
import { ArrowRight, Check } from "lucide-react";

interface LeadCaptureSheetProps {
  clinicSlug: string;
  clinicName: string;
  activeTreatment: TreatmentType;
  simulationId?: string;
  beforeImageUrl?: string;
  afterImageUrl?: string;
}

export default function LeadCaptureSheet({
  clinicSlug,
  clinicName,
  activeTreatment,
  simulationId,
  beforeImageUrl,
  afterImageUrl,
}: LeadCaptureSheetProps) {
  const [patientName, setPatientName] = useState("");
  const [patientPhone, setPatientPhone] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [whatsappUrl, setWhatsappUrl] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setSubmitting(true);

    try {
      const resp = await fetch("/api/leads", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clinicSlug,
          simulationId,
          patientName,
          patientPhone,
          interestedTreatment: activeTreatment,
          beforeImageUrl,
          afterImageUrl,
          consentGiven: true,
        }),
      });

      const data = await resp.json();
      if (!resp.ok) {
        setErrorMsg(data.error || "Could not submit request.");
      } else {
        setWhatsappUrl(data.whatsappUrl);
      }
    } catch {
      setErrorMsg("Network error submitting consultation request.");
    } finally {
      setSubmitting(false);
    }
  };

  if (whatsappUrl) {
    return (
      <div className="mx-auto mt-6 w-full max-w-[410px] rounded-[24px] bg-[#0A1020] p-6 text-center text-[#F4F7FB]">
        <span className="mx-auto flex h-9 w-9 items-center justify-center rounded-full bg-[#2347E8] text-white">
          <Check className="h-4 w-4 stroke-[2.5]" />
        </span>
        <p className="mt-3 text-[16px] font-medium text-white">
          Preview saved for {clinicName}
        </p>
        <p className="mt-1 text-[12.5px] text-[#F4F7FB]/70">
          Continue on WhatsApp to book your clinical visit.
        </p>
        <a
          href={whatsappUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="mt-4 inline-flex items-center gap-2.5 rounded-full bg-[#2347E8] py-1.5 pl-2 pr-5 text-[13px] font-medium text-white transition hover:bg-[#1B3AC7]"
        >
          <span className="flex h-7 w-7 items-center justify-center rounded-full bg-white text-[#2347E8]">
            <ArrowRight className="h-3.5 w-3.5" />
          </span>
          <span>Book Visit on WhatsApp</span>
        </a>
      </div>
    );
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="mx-auto mt-6 w-full max-w-[410px] rounded-[24px] bg-[#F4F7FB] p-5 ring-1 ring-[#0A1020]/6"
    >
      <div className="mb-3 flex items-center justify-between">
        <span className="text-[14px] font-semibold text-[#0A1020]">
          Book your {activeTreatment} visit
        </span>
        <span className="font-mono-fact text-[11px] text-[#2347E8]">
          {clinicName}
        </span>
      </div>

      {errorMsg && (
        <p className="font-mono-fact mb-2.5 text-[11.5px] text-[#2347E8]">
          {errorMsg}
        </p>
      )}

      <div className="grid gap-2 sm:grid-cols-2">
        <input
          type="text"
          required
          placeholder="Your name"
          value={patientName}
          onChange={(e) => setPatientName(e.target.value)}
          className="rounded-full bg-white px-4 py-2.5 text-[12.5px] text-[#0A1020] ring-1 ring-[#0A1020]/10 outline-none transition focus:ring-[#2347E8]"
        />
        <input
          type="tel"
          required
          placeholder="WhatsApp (+212...)"
          value={patientPhone}
          onChange={(e) => setPatientPhone(e.target.value)}
          className="rounded-full bg-white px-4 py-2.5 text-[12.5px] text-[#0A1020] ring-1 ring-[#0A1020]/10 outline-none transition focus:ring-[#2347E8]"
        />
      </div>

      <button
        type="submit"
        disabled={submitting}
        className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#2347E8] py-2.5 px-5 text-[13px] font-medium text-white shadow-[0_8px_20px_rgba(35,71,232,0.25)] transition hover:bg-[#1B3AC7] disabled:opacity-50"
      >
        <span>{submitting ? "Saving preview..." : "Book a visit with this preview"}</span>
        <ArrowRight className="h-3.5 w-3.5" />
      </button>
    </form>
  );
}

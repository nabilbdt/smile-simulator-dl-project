"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import IvoraHeader from "@/components/IvoraHeader";
import QRPosterCard from "@/components/QRPosterCard";
import CompareSlider from "@/components/CompareSlider";
import { Clinic, LeadRecord, LeadStatus, SimulationRecord } from "@/lib/types";
import { ArrowRight, ArrowUpRight, Check, Copy, Eye, X } from "lucide-react";

export default function ClinicDashboardPage() {
  const [clinics, setClinics] = useState<Clinic[]>([]);
  const [selectedSlug, setSelectedSlug] = useState("bright-smile-dental");
  const [leads, setLeads] = useState<LeadRecord[]>([]);
  const [simulations, setSimulations] = useState<SimulationRecord[]>([]);
  const [previewLead, setPreviewLead] = useState<LeadRecord | null>(null);
  const [copiedEmbed, setCopiedEmbed] = useState(false);
  const [origin, setOrigin] = useState("http://localhost:3000");

  useEffect(() => {
    if (typeof window !== "undefined") {
      setOrigin(window.location.origin);
    }
  }, []);

  const loadData = useCallback(async (slug: string) => {
    const [cRes, lRes] = await Promise.all([
      fetch("/api/clinics"),
      fetch(`/api/leads?clinicSlug=${encodeURIComponent(slug)}`),
    ]);
    if (cRes.ok) {
      const cData = await cRes.json();
      setClinics(cData.clinics || []);
    }
    if (lRes.ok) {
      const lData = await lRes.json();
      setLeads(lData.leads || []);
      setSimulations(lData.simulations || []);
    }
  }, []);

  useEffect(() => {
    loadData(selectedSlug);
  }, [selectedSlug, loadData]);

  const activeClinic =
    clinics.find((c) => c.slug === selectedSlug) || {
      id: "cln_bright_smile",
      slug: "bright-smile-dental",
      name: "Ivora Dental Studio",
      tagline: "Implant & AI Cosmetic Smile Simulation Studio",
      primaryColor: "#2347E8",
      whatsappNumber: "212600000000",
      city: "Casablanca",
      createdAt: "",
    };

  const avgLatencyMs =
    simulations.length > 0
      ? Math.round(
          simulations.reduce((sum, s) => sum + s.latencyMs, 0) / simulations.length
        )
      : 0;

  const conversionPct =
    simulations.length > 0
      ? Math.min(100, Math.round((leads.length / simulations.length) * 100))
      : 0;

  const embedCode = `<script src="${origin}/widget.js" data-clinic="${activeClinic.slug}" data-color="#2347E8"></script>`;

  const handleStatusChange = async (leadId: string, status: LeadStatus) => {
    await fetch("/api/leads", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ leadId, status }),
    });
    loadData(selectedSlug);
  };

  const copyEmbedSnippet = async () => {
    await navigator.clipboard.writeText(embedCode);
    setCopiedEmbed(true);
    setTimeout(() => setCopiedEmbed(false), 2000);
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#EDF1F6] px-3 pb-4 pt-2 sm:px-6 sm:pb-6">
      <IvoraHeader />

      <main className="mx-auto mt-1 w-full max-w-[1380px] flex-1 rounded-[32px] border border-white bg-white px-6 py-8 shadow-[0_14px_45px_rgba(10,16,32,0.04)] sm:px-10">
        {/* Header Row */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#EDF1F6] pb-6">
          <div>
            <div className="font-mono-fact flex items-center gap-2 text-[11.5px] text-[#2347E8]">
              <span>— Clinic Management</span>
            </div>
            <h1 className="mt-1 text-[28px] font-semibold tracking-[-0.03em] text-[#0A1020] sm:text-[34px]">
              Patient previews &amp; bookings
            </h1>
          </div>

          <select
            value={selectedSlug}
            onChange={(e) => setSelectedSlug(e.target.value)}
            className="rounded-full bg-[#F4F7FB] px-4 py-2 text-[13px] font-medium text-[#0A1020] ring-1 ring-[#0A1020]/8 outline-none"
          >
            {clinics.map((c) => (
              <option key={c.slug} value={c.slug}>
                {c.name} ({c.city})
              </option>
            ))}
          </select>
        </div>

        {/* 4 Metric Cards Using Navy Night + Frost + Ice */}
        <div className="mt-6 grid grid-cols-2 gap-3.5 sm:grid-cols-4">
          <div className="rounded-[22px] bg-[#0A1020] p-5 text-[#F4F7FB]">
            <span className="font-mono-fact text-[11px] uppercase text-[#F4F7FB]/70">
              Simulations
            </span>
            <div className="mt-2 text-3xl font-semibold tracking-[-0.03em] text-white">
              {simulations.length}
            </div>
          </div>

          <div className="rounded-[22px] bg-[#2347E8] p-5 text-white">
            <span className="font-mono-fact text-[11px] uppercase text-white/80">
              Captured Leads
            </span>
            <div className="mt-2 text-3xl font-semibold tracking-[-0.03em]">
              {leads.length}
            </div>
          </div>

          <div className="rounded-[22px] bg-[#F4F7FB] p-5 ring-1 ring-[#0A1020]/6">
            <span className="font-mono-fact text-[11px] uppercase text-[#566174]">
              Conversion
            </span>
            <div className="mt-2 text-3xl font-semibold tracking-[-0.03em] text-[#0A1020]">
              {conversionPct}%
            </div>
          </div>

          <div className="rounded-[22px] bg-[#F4F7FB] p-5 ring-1 ring-[#0A1020]/6">
            <span className="font-mono-fact text-[11px] uppercase text-[#566174]">
              Mean Latency
            </span>
            <div className="mt-2 text-3xl font-semibold tracking-[-0.03em] text-[#0A1020]">
              {avgLatencyMs > 0 ? `${(avgLatencyMs / 1000).toFixed(2)}s` : "—"}
            </div>
          </div>
        </div>

        {/* Content Grid */}
        <div className="mt-6 grid gap-6 lg:grid-cols-3">
          {/* Leads Inbox */}
          <div className="rounded-[26px] bg-[#F4F7FB] p-6 ring-1 ring-[#0A1020]/6 lg:col-span-2">
            <div className="flex items-center justify-between">
              <span className="text-[16px] font-semibold text-[#0A1020]">
                Patient Consultations
              </span>
              <span className="font-mono-fact rounded-full bg-white px-3 py-1 text-[11px] text-[#566174]">
                {leads.length} leads
              </span>
            </div>

            {leads.length === 0 ? (
              <div className="mt-6 rounded-[22px] bg-white py-14 text-center">
                <p className="text-[14px] font-medium text-[#0A1020]">
                  No consultation requests yet
                </p>
                <p className="mt-1 text-[12.5px] text-[#566174]">
                  Test a smile transformation and submit the booking form to see it here.
                </p>
                <Link
                  href={`/s/${activeClinic.slug}`}
                  className="mt-4 inline-flex items-center gap-2 rounded-full bg-[#2347E8] px-5 py-2 text-[12.5px] font-medium text-white shadow-[0_8px_20px_rgba(35,71,232,0.25)]"
                >
                  <span>Open Smile Simulator</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            ) : (
              <div className="mt-4 overflow-x-auto rounded-[20px] bg-white p-4">
                <table className="w-full text-left text-[13px]">
                  <thead>
                    <tr className="font-mono-fact border-b border-[#EDF1F6] text-[11px] uppercase text-[#566174]">
                      <th className="pb-3">Patient</th>
                      <th className="pb-3">Treatment</th>
                      <th className="pb-3">Status</th>
                      <th className="pb-3 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EDF1F6]">
                    {leads.map((lead) => {
                      const cleanPhone = lead.patientPhone.replace(/[^0-9]/g, "");
                      return (
                        <tr key={lead.id}>
                          <td className="py-3.5">
                            <div className="font-medium text-[#0A1020]">
                              {lead.patientName}
                            </div>
                            <div className="font-mono-fact text-[11px] text-[#566174]">
                              {lead.patientPhone}
                            </div>
                          </td>
                          <td className="py-3.5">
                            <span className="font-mono-fact rounded-full bg-[#2347E8]/10 px-3 py-1 text-[11px] uppercase text-[#2347E8]">
                              {lead.interestedTreatment}
                            </span>
                          </td>
                          <td className="py-3.5">
                            <select
                              value={lead.status}
                              onChange={(e) =>
                                handleStatusChange(
                                  lead.id,
                                  e.target.value as LeadStatus
                                )
                              }
                              className="font-mono-fact rounded-full bg-[#F4F7FB] px-3 py-1 text-[11px] text-[#0A1020] outline-none"
                            >
                              <option value="NEW">NEW</option>
                              <option value="CONTACTED">CONTACTED</option>
                              <option value="BOOKED">BOOKED</option>
                            </select>
                          </td>
                          <td className="py-3.5 text-right">
                            <div className="inline-flex items-center gap-2">
                              {lead.beforeImageUrl && lead.afterImageUrl && (
                                <button
                                  type="button"
                                  onClick={() => setPreviewLead(lead)}
                                  className="inline-flex items-center gap-1 rounded-full bg-[#EDF1F6] px-3 py-1.5 text-[12px] font-medium text-[#0A1020] hover:bg-[#2347E8]/12 hover:text-[#2347E8]"
                                >
                                  <Eye className="h-3.5 w-3.5" />
                                  Compare
                                </button>
                              )}
                              <a
                                href={`https://wa.me/${cleanPhone}`}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 rounded-full bg-[#2347E8] px-3.5 py-1.5 text-[12px] font-medium text-white hover:bg-[#1B3AC7]"
                              >
                                WhatsApp
                                <ArrowUpRight className="h-3.5 w-3.5" />
                              </a>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Right Column: QR + Widget */}
          <div className="space-y-6">
            <QRPosterCard
              clinicName={activeClinic.name}
              clinicSlug={activeClinic.slug}
              appBaseUrl={origin}
            />

            <div className="rounded-[26px] bg-[#0A1020] p-6 text-[#F4F7FB]">
              <div className="flex items-center justify-between">
                <span className="font-mono-fact text-[11px] uppercase text-[#F4F7FB]/70">
                  1-Line Website Embed
                </span>
                <a
                  href="/embed-demo.html"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-[12.5px] font-medium text-[#F4F7FB] hover:text-[#2347E8]"
                >
                  Live Demo <ArrowUpRight className="h-3.5 w-3.5" />
                </a>
              </div>
              <pre className="font-mono-fact mt-3 overflow-x-auto rounded-2xl bg-white/6 p-3.5 text-[11px] leading-relaxed text-[#F4F7FB]">
                {embedCode}
              </pre>
              <button
                type="button"
                onClick={copyEmbedSnippet}
                className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-full bg-[#2347E8] px-4 py-2.5 text-[12.5px] font-medium text-white transition hover:bg-[#1B3AC7]"
              >
                {copiedEmbed ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                <span>{copiedEmbed ? "Embed Copied" : "Copy Script Tag"}</span>
              </button>
            </div>
          </div>
        </div>
      </main>

      {/* Before/After Lead Modal */}
      {previewLead && previewLead.beforeImageUrl && previewLead.afterImageUrl && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#0A1020]/65 p-4 backdrop-blur-xs">
          <div className="w-full max-w-md rounded-[28px] bg-white p-6 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h3 className="text-[15px] font-semibold text-[#0A1020]">
                  {previewLead.patientName} · {previewLead.interestedTreatment}
                </h3>
                <p className="font-mono-fact text-[11px] text-[#566174]">
                  {previewLead.patientPhone}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPreviewLead(null)}
                className="flex h-8 w-8 items-center justify-center rounded-full bg-[#EDF1F6] text-[#0A1020]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <CompareSlider
              beforeUrl={previewLead.beforeImageUrl}
              afterUrl={previewLead.afterImageUrl}
              treatmentLabel={previewLead.interestedTreatment}
              latencyMs={avgLatencyMs || 650}
              backendUsed="saved_lead"
            />
          </div>
        </div>
      )}
    </div>
  );
}

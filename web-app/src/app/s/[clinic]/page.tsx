"use client";

import React, { use, useCallback, useState } from "react";
import CameraCapture from "@/components/CameraCapture";
import TreatmentTabs from "@/components/TreatmentTabs";
import CompareSlider from "@/components/CompareSlider";
import { SimulationApiResponse, TreatmentType } from "@/lib/types";
import { Loader2, RotateCcw } from "lucide-react";

const TREATMENT_LABELS: Record<TreatmentType, string> = {
  whitening: "Whitening",
  aligners: "Aligners",
  veneers: "Veneers",
};

export default function ClinicSimulatorPage({
  params,
}: {
  params: Promise<{ clinic: string }>;
}) {
  const { clinic: clinicSlug } = use(params);

  const [sourceBlob, setSourceBlob] = useState<Blob | null>(null);
  const [activeTreatment, setActiveTreatment] = useState<TreatmentType>("whitening");
  const [cache, setCache] = useState<Partial<Record<TreatmentType, SimulationApiResponse>>>({});
  const [isLoading, setIsLoading] = useState(false);
  const [rejectionMessage, setRejectionMessage] = useState<string | null>(null);

  const runSimulation = useCallback(
    async (blob: Blob, treatment: TreatmentType) => {
      setIsLoading(true);
      setRejectionMessage(null);

      try {
        const form = new FormData();
        form.append("image", blob, "selfie.jpg");
        form.append("treatment", treatment);
        form.append("clinicSlug", clinicSlug);
        form.append("includeDebugMask", "false");

        const resp = await fetch("/api/simulate", {
          method: "POST",
          body: form,
        });

        const payload = await resp.json();
        if (!resp.ok) {
          const msg =
            payload?.detail?.message ||
            payload?.message ||
            payload?.error ||
            "Face bright light and give a wide open smile.";
          setRejectionMessage(msg);
          return;
        }

        const sim = payload as SimulationApiResponse;
        setCache((prev) => ({ ...prev, [treatment]: sim }));
      } catch {
        setRejectionMessage("AI service unreachable on port 8000.");
      } finally {
        setIsLoading(false);
      }
    },
    [clinicSlug]
  );

  const handleNewSelfie = (blob: Blob) => {
    setSourceBlob(blob);
    setCache({});
    runSimulation(blob, activeTreatment);
  };

  const handleSwitchTreatment = (nextTreatment: TreatmentType) => {
    setActiveTreatment(nextTreatment);
    if (cache[nextTreatment]) return;
    if (sourceBlob) {
      runSimulation(sourceBlob, nextTreatment);
    }
  };

  const handleReset = () => {
    setSourceBlob(null);
    setCache({});
    setRejectionMessage(null);
  };

  const currentResult = cache[activeTreatment];
  const cachedFlags: Partial<Record<TreatmentType, boolean>> = {
    whitening: Boolean(cache.whitening),
    aligners: Boolean(cache.aligners),
    veneers: Boolean(cache.veneers),
  };

  return (
    <div className="h-dvh w-screen overflow-hidden bg-[#EDF1F6] p-3 sm:p-5">
      <main className="mx-auto flex h-full w-full max-w-[1440px] flex-col items-center overflow-hidden rounded-[32px] border border-white bg-white p-4 shadow-[0_14px_45px_rgba(10,16,32,0.04)] sm:p-6">
        {/* Top Preview Tabs Bar Only */}
        <div className="flex shrink-0 flex-wrap items-center justify-center gap-3 pb-4">
          <TreatmentTabs
            active={activeTreatment}
            cachedTreatments={cachedFlags}
            isLoading={isLoading}
            onSelect={handleSwitchTreatment}
          />

          {(currentResult || rejectionMessage) && !isLoading && (
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#F4F7FB] px-4 py-2.5 text-[13px] font-medium text-[#0A1020] ring-1 ring-[#0A1020]/8 transition hover:bg-[#2347E8] hover:text-white"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>New Photo</span>
            </button>
          )}
        </div>

        {rejectionMessage && (
          <div className="font-mono-fact mb-3 shrink-0 rounded-full bg-[#2347E8]/10 px-5 py-1.5 text-[12px] text-[#2347E8]">
            {rejectionMessage}
          </div>
        )}

        {/* Full-Size Simulator Workspace (No Scrolling) */}
        <div className="flex min-h-0 w-full flex-1 items-center justify-center">
          {isLoading ? (
            <div className="flex h-full max-h-[calc(100dvh-135px)] w-full max-w-4xl flex-col items-center justify-center rounded-[28px] bg-[#F4F7FB]">
              <Loader2 className="h-10 w-10 animate-spin text-[#2347E8]" />
            </div>
          ) : currentResult ? (
            <CompareSlider
              beforeUrl={currentResult.before_url}
              afterUrl={currentResult.after_url}
              treatmentLabel={TREATMENT_LABELS[activeTreatment]}
            />
          ) : (
            <CameraCapture
              isProcessing={isLoading}
              onSelectBlob={handleNewSelfie}
            />
          )}
        </div>
      </main>
    </div>
  );
}

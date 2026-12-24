import { NextRequest, NextResponse } from "next/server";
import { getClinicBySlug, listClinics, recordSimulation } from "@/lib/store";
import { SimulationApiResponse, TreatmentType } from "@/lib/types";

const AI_SERVICE_URL = process.env.AI_SERVICE_URL || "http://127.0.0.1:8000";

export async function POST(req: NextRequest) {
  try {
    const incoming = await req.formData();
    const image = incoming.get("image");
    const treatment = (incoming.get("treatment") as TreatmentType) || "whitening";
    const clinicSlug = (incoming.get("clinicSlug") as string) || "bright-smile-dental";
    const includeDebugMask = incoming.get("includeDebugMask") ?? "true";

    if (!image || !(image instanceof Blob)) {
      return NextResponse.json({ error: "Missing selfie image file" }, { status: 400 });
    }

    const upstreamForm = new FormData();
    upstreamForm.append("image", image, "selfie.jpg");
    upstreamForm.append("treatment", treatment);
    upstreamForm.append("include_debug_mask", String(includeDebugMask));

    const resp = await fetch(`${AI_SERVICE_URL}/api/v1/simulate`, {
      method: "POST",
      body: upstreamForm,
    });

    const data = await resp.json();
    if (!resp.ok) {
      return NextResponse.json(data, { status: resp.status });
    }

    const sim = data as SimulationApiResponse;
    const clinic = getClinicBySlug(clinicSlug) || listClinics()[0];

    recordSimulation({
      id: sim.simulation_id,
      clinicId: clinic.id,
      clinicSlug: clinic.slug,
      treatment: sim.treatment,
      backendUsed: sim.backend_used,
      beforeImageUrl: sim.before_url,
      afterImageUrl: sim.after_url,
      maskDebugUrl: sim.mask_debug_url,
      latencyMs: sim.timings.total_ms,
    });

    return NextResponse.json(sim);
  } catch (err) {
    return NextResponse.json(
      {
        error: "Failed to reach AI Smile Service on port 8000.",
        detail: String(err),
      },
      { status: 503 }
    );
  }
}
